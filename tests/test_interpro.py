"""Exercise the actual InterPro loader without loading model tokenizers."""
import gzip
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np

src = Path(__file__).resolve().parents[1] / "src"
package = ModuleType("dataset")
package.__path__ = [str(src / "dataset")]
with patch.object(sys, "path", [str(src)] + sys.path), patch.dict(
    sys.modules, {"dataset": package, "dataset.base": SimpleNamespace(BaseDataset=object),
                  "dataset.cath": SimpleNamespace(CATHLabelMappingDataset=object)}
):
    import interpro_sifts
    from dataset.interpro import InterProFunctionDataset


class Chain:
    def __init__(self, numbers, codes=None):
        self.residue_index = np.array(numbers)
        self.insertion_code = codes or [""] * len(self.residue_index)

    def __len__(self):
        return len(self.residue_index)


class TestInterPro(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "interpro"
        self.folder.mkdir()
        self.dataset = d = InterProFunctionDataset.__new__(InterProFunctionDataset)
        d.data_path = tmp.name
        d.target_field = "binding_label"
        d.split = "validation"
        d.NONE_RETURN_LOAD_STRUCTURE = None
        self.stats = d._get_init_cnt_stats()

    def run_case(self, segments, chain, region, accession="P00441"):
        with gzip.open(self.folder / "uniprot_segments_observed.tsv.gz", "wt") as f:
            f.write("# fixture\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n")
            for segment in segments:
                f.write("3kh4\tA\tP00441\t" + segment.replace(" ", "\t") + "\n")
        d = self.dataset
        d.data = [dict(pdb_id="3kh4", chain_id="A", fragments=region, uniprot_id=accession)]
        d.get_pdb_chain = lambda *args: chain
        d.prepare_structure_loading()
        result = d.load_structure(0, self.stats)
        return result and result[d.target_field]

    def test_3kh4(self):
        labels = self.run_case(["1 153 1 153 2 154"], Chain(range(1, 154)), "139-150")
        self.assertEqual([i for i, x in enumerate(labels, 1) if x], list(range(138, 150)))

    def test_insertion_and_gap(self):
        chain = Chain([-1, 0, 0, 1, 2, 3], ["", "", "A", "", "", ""])
        self.assertEqual(self.run_case(["1 3 -1 0A 10 12", "5 6 2 3 14 15"], chain, "12-14"),
                         [0, 0, 1, 0, 1, 0])

    def test_missing_residue_requires_exact_mapping(self):
        # As in 3iqj, the interior number may fall outside both endpoints.
        with patch.object(interpro_sifts, "urlopen", side_effect=OSError("XML required")):
            with self.assertRaisesRegex(OSError, "XML required"):
                self.run_case(["1 4 1 4 11 14"], Chain([1, 262, 4]), "12-13")

    def test_wrong_accession_and_empty_region(self):
        self.assertIsNone(self.run_case(["1 2 1 2 11 12"], Chain([1, 2]), "1-2", "other"))
        self.assertIsNone(self.run_case(["1 2 1 2 11 12"], Chain([1, 2]), "1-2"))
        self.assertEqual(self.stats["cnt_wrong_chain"], 1)
        self.assertEqual(self.stats["cnt_no_aligned_regions"], 1)

    def test_ambiguous_segment_uses_xml(self):
        folder = self.folder / "sifts_xml"
        folder.mkdir()
        with gzip.open(folder / "3kh4.xml.gz", "wt") as f:
            f.write('<entry xmlns="urn:sifts" dbAccessionId="3kh4">')
            for number, position, chain, detail in [
                ("1", 11, "A", ""), ("2A", 12, "A", ""), ("3", 12, "B", ""),
                ("3", 12, "A", "<residueDetail>Not_Observed</residueDetail>"),
            ]:
                f.write(f'<residue><crossRefDb dbSource="PDB" dbChainId="{chain}" dbResNum="{number}"/>'
                        f'<crossRefDb dbSource="UniProt" dbAccessionId="P00441" dbResNum="{position}"/>'
                        f'{detail}</residue>')
            f.write('</entry>')
        chain = Chain([1, 2, 3], ["", "A", ""])
        self.assertEqual(self.run_case(["1 3 1 3 11 12"], chain, "12-12"), [0, 1, 0])

    def test_legacy_cache_requires_migration(self):
        old = self.folder / "processed_structured_binding_label_validation"
        old.touch()
        self.assertNotEqual(str(old), self.dataset.get_target_file_name())
        with self.assertRaisesRegex(RuntimeError, "relabel_interpro"):
            self.dataset.process_data_from_scratch()
