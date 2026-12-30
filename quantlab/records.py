"""Read and write the small, portable CSV ledgers for the three extension labs."""

import csv


def rows(path, columns=None):
    """Reject ragged records and repeated keys before converting rows to dicts."""
    with path.open(encoding="utf-8", newline="") as stream:
        try:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if not header or len(set(header)) != len(header) or "" in header:
                raise ValueError(f"{path.name}: missing or duplicate column")
            if columns is not None and set(header) != set(columns):
                raise ValueError(f"{path.name}: unexpected columns")
            records = []
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(
                        f"{path.name}: wrong width on line {reader.line_num}"
                    )
                records.append(dict(zip(header, row)))
            if not records:
                raise ValueError(f"{path.name}: no data rows")
            return records
        except csv.Error as err:
            raise ValueError(f"{path.name}: invalid CSV") from err


def write_rows(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(records)
