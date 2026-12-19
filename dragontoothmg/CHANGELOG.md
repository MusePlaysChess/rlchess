# Changelog (tissatussa version)

Changes in this fork on top of the IlikeChooros / Pasmolnicki fork
(commit `c46258a`, 2025-12-20). Newest first.

## 2026-11-05: fixed-seed Zobrist keys
- `constants.go`: the Zobrist keys come from `rand.New(rand.NewSource(ZobristSeed))` instead of the global `math/rand` source, which Go seeds randomly in every process. Hashes are now the same in every run, so an engine's node count at a fixed depth (a "bench signature") is reproducible.
- New exported constant `ZobristSeed`.
- New test `zobrist_test.go`: the keys follow from the seed, and none is duplicated.
- Hash values differ from earlier versions (they were random before, so nothing could rely on them).

## 2026-11-05: IsCapture fix
- `util.go`: `IsCapture` also requires `b.enpassant != 0` for the en-passant case. Square 0 (a1) means "no en-passant square", so a pawn push to an empty a1 used to count as a capture.
- New test `iscapture_test.go` (7 cases; it fails on the old code).

## 2026-11-04: new base and additions
- Based on the IlikeChooros / Pasmolnicki fork instead of Dylan D. Hunn's original.
- Module path `github.com/tissatussa/dragontoothmg`.
- `movegen.go`: `GenerateLegalMovesInto(buf)` and `GenerateMovesForPieceInto(buf, piece)` (no allocation), `GenerateCapturesAndPromotionsInto(buf)` (tactical moves only; side to move not in check).
- New `attacks_public.go`: `KnightAttacks`, `KingAttacks`, `PawnAttacks`, `AttackersTo`, `GivesCheck`.
- New test `tactical_test.go`.
