package dragontoothmg

import "math/bits"

/*
Public attack primitives.

These expose attack information the package already computes internally for move
generation (the knight/king masks and the magic slider attacks), plus two small
derived helpers, so external consumers can implement Static Exchange Evaluation
(SEE), mobility, threat and check evaluation without re-deriving any of it.

Everything here is additive: it only reads existing internal tables/functions and
introduces no changes to existing exported behaviour.
*/

// KnightAttacks returns the squares a knight on `square` attacks
// (occupancy-independent).
func KnightAttacks(square uint8) uint64 { return knightMasks[square] }

// KingAttacks returns the squares a king on `square` attacks
// (occupancy-independent).
func KingAttacks(square uint8) uint64 { return kingMasks[square] }

// PawnAttacks returns the squares a pawn of the given colour on `square`
// attacks. byBlack=false is a white pawn (captures up the board), byBlack=true is
// a black pawn (captures down the board).
func PawnAttacks(byBlack bool, square uint8) uint64 {
	p := uint64(1) << square
	if byBlack {
		return ((p &^ onlyFile[7]) >> 7) | ((p &^ onlyFile[0]) >> 9)
	}
	return ((p &^ onlyFile[0]) << 7) | ((p &^ onlyFile[7]) << 9)
}

// AttackersTo returns the set of pieces of BOTH colours that attack `square`
// under the supplied occupancy `occ`. Passing an occupancy with the front
// attacker(s) removed yields x-ray attackers, which is exactly what SEE needs.
// Leaper attacks are occupancy-independent; only the slider rays use `occ`.
func AttackersTo(b *Board, square uint8, occ uint64) uint64 {
	var a uint64
	// Reverse-attack trick: a white pawn attacks `square` iff a black-pawn attack
	// pattern from `square` lands on a white pawn, and vice versa.
	a |= PawnAttacks(true, square) & b.White.Pawns
	a |= PawnAttacks(false, square) & b.Black.Pawns
	a |= knightMasks[square] & (b.White.Knights | b.Black.Knights)
	a |= kingMasks[square] & (b.White.Kings | b.Black.Kings)
	bishopsQueens := b.White.Bishops | b.Black.Bishops | b.White.Queens | b.Black.Queens
	rooksQueens := b.White.Rooks | b.Black.Rooks | b.White.Queens | b.Black.Queens
	a |= CalculateBishopMoveBitboard(square, occ) & bishopsQueens
	a |= CalculateRookMoveBitboard(square, occ) & rooksQueens
	return a & occ
}

// GivesCheck reports whether making move `m` would put the opponent's king in
// check, computed WITHOUT mutating the board (no make/undo). It detects both
// direct checks (the moved or promoted piece attacks the king from its
// destination) and discovered checks (vacating the origin opens a friendly slider
// onto the king). Two rare special cases are not modelled -- a rook check
// delivered by castling, and a discovered check revealed by an en-passant capture
// -- so use Make + OurKingInCheck if you need those to be exact.
func GivesCheck(b *Board, m Move) bool {
	var enemyKing uint64
	if b.Wtomove {
		enemyKing = b.Black.Kings
	} else {
		enemyKing = b.White.Kings
	}
	if enemyKing == 0 {
		return false
	}
	ksq := uint8(bits.TrailingZeros64(enemyKing))
	from, to := m.From(), m.To()
	fromBB, toBB := uint64(1)<<from, uint64(1)<<to
	postOcc := ((b.White.All | b.Black.All) &^ fromBB) | toBB

	// The piece that ends up on `to` (the promoted piece for a promotion).
	pt := m.Promote()
	if pt == Nothing {
		t, _ := GetPieceType(from, b)
		pt = Piece(t)
	}
	switch pt { // direct check from `to`
	case Pawn:
		if PawnAttacks(!b.Wtomove, to)&enemyKing != 0 {
			return true
		}
	case Knight:
		if knightMasks[to]&enemyKing != 0 {
			return true
		}
	case Bishop:
		if CalculateBishopMoveBitboard(to, postOcc)&enemyKing != 0 {
			return true
		}
	case Rook:
		if CalculateRookMoveBitboard(to, postOcc)&enemyKing != 0 {
			return true
		}
	case Queen:
		if (CalculateBishopMoveBitboard(to, postOcc)|CalculateRookMoveBitboard(to, postOcc))&enemyKing != 0 {
			return true
		}
	}
	// Discovered check: a friendly slider (other than the piece just moved to
	// `to`) that now attacks the king through the vacated `from` square.
	var ourBishops, ourRooks, ourQueens uint64
	if b.Wtomove {
		ourBishops, ourRooks, ourQueens = b.White.Bishops, b.White.Rooks, b.White.Queens
	} else {
		ourBishops, ourRooks, ourQueens = b.Black.Bishops, b.Black.Rooks, b.Black.Queens
	}
	diag := CalculateBishopMoveBitboard(ksq, postOcc) & (ourBishops | ourQueens) &^ toBB
	ortho := CalculateRookMoveBitboard(ksq, postOcc) & (ourRooks | ourQueens) &^ toBB
	return (diag | ortho) != 0
}
