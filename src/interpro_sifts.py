"""Project InterPro UniProt intervals onto observed PDB author residue IDs."""
import gzip
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

PREFIX = "processed_structured_sifts_v1_"
TABLE = "uniprot_segments_observed.tsv.gz"
HEADER = "PDB CHAIN SP_PRIMARY RES_BEG RES_END PDB_BEG PDB_END SP_BEG SP_END".split()


def _segments(keys, segments):
    """Return None when the coarse table cannot unambiguously place a segment."""
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        return None
    positions = {}
    for rb, re_, begin, end, first, last in segments:
        first, last = int(first), int(last)
        span = last - first
        if int(re_) - int(rb) != span or span < 0:
            return None
        # Even numeric endpoints can hide author renumbering inside a gap.
        # Walk the segment only if all observed residues are present in order.
        if begin not in index or end not in index or index[end] - index[begin] != span:
            return None
        pairs = zip(keys[index[begin]:index[end] + 1], range(first, last + 1))
        for key, position in pairs:
            if positions.setdefault(key, position) != position:
                return None
    return positions


def _xml_positions(path, pdb, chain, accession, date):
    positions = {}
    with gzip.open(path) as stream:
        root = ET.parse(stream).getroot()
    if root.get("dbAccessionId", "").lower() != pdb:
        raise ValueError(f"Unexpected PDB entry in {path}")
    if date and root.get("date") != date:
        raise ValueError(f"{path} does not match SIFTS table date {date}")
    for residue in root.iterfind(".//{*}residue"):
        if any(d.text == "Not_Observed" for d in residue.findall("{*}residueDetail")):
            continue
        refs = residue.findall("{*}crossRefDb")
        for ref in refs:
            if ref.get("dbSource") != "PDB" or ref.get("dbChainId") != chain:
                continue
            key = ref.get("dbResNum")
            if not key or key == "null":
                continue
            for sp in refs:
                if sp.get("dbSource") == "UniProt" and sp.get("dbAccessionId") == accession:
                    position = int(sp.attrib["dbResNum"])
                    if positions.setdefault(key, position) != position:
                        raise ValueError(f"Conflicting SIFTS mappings for {pdb} {chain} {key}")
    if not positions:
        raise ValueError(f"No XML mapping for {pdb} {chain} {accession} despite TSV match")
    return positions


class Sifts:
    def __init__(self, directory, download_xml=False):
        self.xml_dir = Path(directory) / "sifts_xml"
        self.download_xml = download_xml
        self.by_pdb = defaultdict(list)
        with gzip.open(Path(directory) / TABLE, "rt") as f:
            header = next(f, "")
            self.date = None
            while header.startswith("#"):
                match = re.search(r"\d{4}/\d{2}/\d{2}", header)
                if match:
                    self.date = match.group().replace("/", "-")
                header = next(f, "")
            if header.rstrip().split("\t") != HEADER:
                raise ValueError(f"Invalid header in {TABLE}")
            for line in f:
                pdb, rest = line.rstrip().split("\t", 1)
                self.by_pdb[pdb.lower()].append(rest)
        if not self.by_pdb:
            raise ValueError(f"Empty {TABLE}")

    def label(self, row, chain):
        left, right = map(int, row["fragments"].split("-"))
        if not 1 <= left <= right:
            raise ValueError(f"Invalid UniProt region {row['fragments']}")
        pdb, auth, accession = row["pdb_id"].lower(), row["chain_id"], row["uniprot_id"]
        prefix = f"{auth}\t{accession}\t"
        segments = [line.split("\t")[2:] for line in self.by_pdb.get(pdb, ())
                    if line.startswith(prefix)]
        if not segments:
            return None
        keys = [f"{int(n)}{code.strip()}" for n, code in
                zip(chain.residue_index, chain.insertion_code, strict=True)]
        if len(keys) != len(chain):
            raise ValueError(f"Inconsistent chain length for {pdb} {auth}")
        positions = _segments(keys, segments)
        if positions is None:
            positions = self._exact(pdb, auth, accession)
        return [int(left <= positions.get(key, -1) <= right) for key in keys]

    def _exact(self, pdb, auth, accession):
        if not re.fullmatch("[a-z0-9]{4}", pdb):
            raise ValueError(f"Invalid PDB ID {pdb}")
        path = self.xml_dir / f"{pdb}.xml.gz"
        if not path.exists() and self.download_xml:
            self.xml_dir.mkdir(exist_ok=True)
            url = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/" + path.name
            with TemporaryDirectory(dir=self.xml_dir) as tmp:
                download = Path(tmp) / path.name
                with urlopen(url, timeout=60) as response:
                    download.write_bytes(response.read())
                positions = _xml_positions(download, pdb, auth, accession, self.date)
                download.replace(path)
                return positions
        if not path.exists():
            raise FileNotFoundError(f"Ambiguous segment requires {path}. Use --download-xml during migration.")
        return _xml_positions(path, pdb, auth, accession, self.date)
