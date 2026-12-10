# Polygon Packing Records

Record packings of unit regular polygons in the smallest regular polygon
containers, for the problems on
[Erich Friedman's Packing Center](https://erich-friedman.github.io/packing/).

In July 2026 I was credited with **52 records** across 14 tables, 41 of them
still standing on August 16, 2026. Every claim can be re-checked from its
exact coordinates. Full list: [LEDGER.md](LEDGER.md).

<p align="center">
  <img src="images/tri_in_oct_34.png" width="300"
       alt="34 unit triangles in the smallest known regular octagon">
  <br><em>34 triangles in an octagon of side 1.86454…</em>
</p>

| Table | Credited | Standing | n |
|---|---|---|---|
| Triangles in pentagons | 8 | 8 | 28, 29, 30, 34, 35, 36, 42, 43 |
| Triangles in octagons | 7 | 7 | 31–37 |
| Triangles in hexagons | 1 | 1 | 36 |
| Squares in octagons | 9 | 4 | 26, 31, 32, 33, 35, 36, 38, 39, 40 |
| Squares in triangles | 3 | 3 | 41, 42, 43 |
| Squares in hexagons | 2 | 2 | 30, 40 |
| Pentagons in hexagons | 6 | 4 | 26–31 |
| Pentagons in octagons | 3 | 1 | 29, 30, 31 |
| Pentagons in squares | 1 | 1 | 8 |
| Pentagons in triangles | 1 | 1 | 26 |
| Hexagons in pentagons | 5 | 4 | 5, 26, 27, 30, 32 |
| Hexagons in hexagons | 2 | 2 | 32, 33 |
| Octagons in triangles | 2 | 2 | 14, 18 |
| Octagons in hexagons | 2 | 1 | 6, 20 |

## Repository

- `records/`: coordinates of every submitted packing, the ledger as CSV, and certificates
- `data/`: dated scrapes of the record tables, July 4 to August 16, 2026
- `polypack/`: the search and verification toolkit
- `tests/`: re-derives the claimed values from the coordinates

## Usage

```bash
pip install -e ".[test]"      # add [cuda] for GPU search
pytest -q -m "not slow"       # verify claimed values
python records/certify_interval.py

polypack-search 21 3 6 --batch 512 --rounds 40   # 21 triangles in a hexagon
polypack-validate result.json --polish --squeeze
```

Built on [Flamethr0wer's polygon-packer](https://github.com/Flamethr0wer/polygon-packer).
Licensed under GPL-3.0.
