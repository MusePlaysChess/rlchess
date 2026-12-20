// rlchess: a small chess engine whose evaluation is a linear
// piece-square model trained by TD(lambda) self-play. Search is plain
// alpha-beta with quiescence. Designed to train and play comfortably
// on 4 CPU cores: no network, no MCTS, weights are 384 floats.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

// Weights[piece][square], piece 0=pawn..5=king, square from White's
// perspective (a1=0). Black pieces use the mirrored square.
type Weights [6][64]float64

func initialWeights() Weights {
	var w Weights
	material := [6]float64{100, 320, 330, 500, 950, 0}
	// Rough centralisation bonus, replaced by training.
	for p := 0; p < 6; p++ {
		for sq := 0; sq < 64; sq++ {
			file, rank := sq%8, sq/8
			centre := 3.5 - math.Abs(float64(file)-3.5) - math.Abs(float64(rank)-3.5)
			w[p][sq] = material[p] + centre*4
			if p == 0 {
				w[p][sq] += float64(rank) * 6 // pawn advancement
			}
			if p == 5 {
				w[p][sq] = -centre * 10 // king toward corners early
			}
		}
	}
	return w
}

func pieceBitboards(b *dt.Board, white bool) [6]uint64 {
	bb := b.Black
	if white {
		bb = b.White
	}
	return [6]uint64{bb.Pawns, bb.Knights, bb.Bishops, bb.Rooks, bb.Queens, bb.Kings}
}

// features returns sparse (index, sign) pairs; index = piece*64+square.
func features(b *dt.Board) [][2]int {
	var out [][2]int
	for _, white := range []bool{true, false} {
		sign := 1
		if !white {
			sign = -1
		}
		for p, bb := range pieceBitboards(b, white) {
			for bb != 0 {
				sq := bits.TrailingZeros64(bb)
				bb &= bb - 1
				use := sq
				if !white {
					use = sq ^ 56
				}
				out = append(out, [2]int{p*64 + use, sign})
			}
		}
	}
	return out
}

func evalWhite(b *dt.Board, w *Weights) float64 {
	score := 0.0
	for _, f := range features(b) {
		score += float64(f[1]) * w[f[0]/64][f[0]%64]
	}
	return score
}

func evalSide(b *dt.Board, w *Weights) float64 {
	s := evalWhite(b, w)
	if b.Wtomove {
		return s
	}
	return -s
}

var pieceValue = [7]float64{0, 100, 320, 330, 500, 950, 20000}

func isEnPassant(b *dt.Board, m dt.Move) bool {
	from := uint64(1) << m.From()
	to := uint64(1) << m.To()
	own, opp := b.White, b.Black
	if !b.Wtomove {
		own, opp = b.Black, b.White
	}
	if own.Pawns&from == 0 {
		return false
	}
	occupied := opp.Pawns | opp.Knights | opp.Bishops | opp.Rooks | opp.Queens | opp.Kings |
		own.Pawns | own.Knights | own.Bishops | own.Rooks | own.Queens | own.Kings
	if occupied&to != 0 {
		return false
	}
	return m.From()%8 != m.To()%8 // diagonal pawn move to empty square
}

func moveScore(b *dt.Board, m dt.Move) float64 {
	// MVV-LVA-ish ordering using victim value on the destination.
	to := uint64(1) << m.To()
	opp := b.Black
	if !b.Wtomove {
		opp = b.White
	}
	if isEnPassant(b, m) {
		return pieceValue[1] * 10
	}
	boards := [6]uint64{opp.Pawns, opp.Knights, opp.Bishops, opp.Rooks, opp.Queens, opp.Kings}
	score := 0.0
	for i, bb := range boards {
		if bb&to != 0 {
			score = pieceValue[i+1] * 10
			break
		}
	}
	if m.Promote() != dt.Nothing {
		score += pieceValue[m.Promote()]
	}
	return score
}

func orderMoves(b *dt.Board, moves []dt.Move) {
	sort.Slice(moves, func(i, j int) bool { return moveScore(b, moves[i]) > moveScore(b, moves[j]) })
}

const mateScore = 100000.0

func qsearch(b *dt.Board, w *Weights, alpha, beta float64, ply int) float64 {
	stand := evalSide(b, w)
	if stand >= beta {
		return beta
	}
	if stand > alpha {
		alpha = stand
	}
	if ply > 12 {
		return alpha
	}
	var moves []dt.Move
	for _, m := range b.GenerateLegalMoves() {
		if moveScore(b, m) > 0 {
			moves = append(moves, m)
		}
	}
	orderMoves(b, moves)
	for _, m := range moves {
		b.Make(m)
		score := -qsearch(b, w, -beta, -alpha, ply+1)
		b.Undo()
		if score >= beta {
			return beta
		}
		if score > alpha {
			alpha = score
		}
	}
	return alpha
}

type ttEntry struct {
	depth int
	score float64
	flag  int // 0 exact, 1 lower, 2 upper
	move  dt.Move
}

type ttFixedEntry struct {
	key   uint64
	score float64
	depth int16
	flag  int8
	move  dt.Move
	used  bool
}

type Searcher struct {
	useHistory bool
	useKillers bool
	useFixedTT bool
	limit      int64
	deadline   int64 // unix nano, 0 = none
	stopped    bool  // deadline exceeded; unwind immediately
	tt         map[uint64]ttEntry
	ttFixed    []ttFixedEntry
	ttMask     uint64
	killers    [128][2]dt.Move
	history    [2][64][64]int
	nodes      int64
}

func NewSearcher() *Searcher {
	return &Searcher{tt: make(map[uint64]ttEntry, 1<<16), useHistory: true, useKillers: true}
}

// enableFixedTT switches to the fixed-size TT from dev/tt-eval:
// 524288 entries (16 MiB Hash default), depth-preferred replacement.
func (s *Searcher) enableFixedTT() {
	s.useFixedTT = true
	s.ttFixed = make([]ttFixedEntry, 524288)
	s.ttMask = 524288 - 1
}

func (s *Searcher) ttProbe(key uint64) (ttEntry, bool) {
	if s.useFixedTT {
		e := s.ttFixed[key&s.ttMask]
		if e.used && e.key == key {
			return ttEntry{depth: int(e.depth), score: e.score, flag: int(e.flag), move: e.move}, true
		}
		return ttEntry{}, false
	}
	e, ok := s.tt[key]
	return e, ok
}

func (s *Searcher) ttStore(key uint64, depth int, score float64, flag int, move dt.Move) {
	if s.useFixedTT {
		slot := &s.ttFixed[key&s.ttMask]
		if slot.used && slot.key != key && int(slot.depth) > depth {
			return
		}
		*slot = ttFixedEntry{key: key, score: score, depth: int16(depth), flag: int8(flag), move: move, used: true}
		return
	}
	s.tt[key] = ttEntry{depth: depth, score: score, flag: flag, move: move}
}

func (s *Searcher) orderMoves(b *dt.Board, moves []dt.Move, ttMove dt.Move, ply int) {
	side := 0
	if !b.Wtomove {
		side = 1
	}
	score := func(m dt.Move) float64 {
		if m == ttMove {
			return 1e9
		}
		if v := moveScore(b, m); v > 0 {
			return 1e6 + v
		}
		if ply < 128 && s.useKillers {
			if m == s.killers[ply][0] {
				return 9e5
			}
			if m == s.killers[ply][1] {
				return 8e5
			}
		}
		if !s.useHistory {
			return 0
		}
		return float64(s.history[side][m.From()][m.To()])
	}
	sort.Slice(moves, func(i, j int) bool { return score(moves[i]) > score(moves[j]) })
}

func hasNonPawnMaterial(b *dt.Board) bool {
	bb := b.Black
	if b.Wtomove {
		bb = b.White
	}
	return bb.Knights|bb.Bishops|bb.Rooks|bb.Queens != 0
}

func (s *Searcher) search(b *dt.Board, w *Weights, depth int, alpha, beta float64, ply int, allowNull bool) float64 {
	if depth <= 0 {
		return qsearch(b, w, alpha, beta, ply)
	}
	s.nodes++
	inCheck := b.OurKingInCheck()
	if inCheck {
		depth++ // check extension
	}
	alphaOrig := alpha
	var ttMove dt.Move
	if e, ok := s.tt[b.Hash()]; ok {
		ttMove = e.move
		if e.depth >= depth && ply > 0 {
			if e.flag == 0 {
				return e.score
			}
			if e.flag == 1 && e.score > alpha {
				alpha = e.score
			}
			if e.flag == 2 && e.score < beta {
				beta = e.score
			}
			if alpha >= beta {
				return e.score
			}
		}
	}
	// Null-move pruning.
	if allowNull && !inCheck && depth >= 3 && hasNonPawnMaterial(b) && evalSide(b, w) >= beta {
		b.MakeNullMove()
		score := -s.search(b, w, depth-3, -beta, -beta+1, ply+1, false)
		b.UndoNullMove()
		if score >= beta {
			return beta
		}
	}
	moves := b.GenerateLegalMoves()
	if len(moves) == 0 {
		if inCheck {
			return -mateScore + float64(ply)
		}
		return 0
	}
	if b.Halfmoveclock >= 100 {
		return 0
	}
	s.orderMoves(b, moves, ttMove, ply)
	best := math.Inf(-1)
	var bestMove dt.Move
	side := 0
	if !b.Wtomove {
		side = 1
	}
	for i, m := range moves {
		isCapture := moveScore(b, m) > 0
		b.Make(m)
		var score float64
		if i == 0 {
			score = -s.search(b, w, depth-1, -beta, -alpha, ply+1, true)
		} else {
			reduction := 0
			if depth >= 3 && i >= 3 && !isCapture && !inCheck {
				reduction = 1
				if i >= 8 {
					reduction = 2
				}
			}
			score = -s.search(b, w, depth-1-reduction, -alpha-1, -alpha, ply+1, true)
			if score > alpha && (reduction > 0 || score < beta) {
				score = -s.search(b, w, depth-1, -beta, -alpha, ply+1, true)
			}
		}
		b.Undo()
		if score > best {
			best = score
			bestMove = m
		}
		if score > alpha {
			alpha = score
		}
		if alpha >= beta {
			if !isCapture && ply < 128 {
				if s.killers[ply][0] != m {
					s.killers[ply][1] = s.killers[ply][0]
					s.killers[ply][0] = m
				}
				s.history[side][m.From()][m.To()] += depth * depth
			}
			break
		}
	}
	flag := 0
	if best <= alphaOrig {
		flag = 2
	} else if best >= beta {
		flag = 1
	}
	s.tt[b.Hash()] = ttEntry{depth: depth, score: best, flag: flag, move: bestMove}
	return best
}

func bestMove(b *dt.Board, w *Weights, depth int, rng *rand.Rand, epsilon float64) (dt.Move, float64) {
	moves := b.GenerateLegalMoves()
	if len(moves) == 0 {
		return 0, 0
	}
	if epsilon > 0 && rng.Float64() < epsilon {
		return moves[rng.Intn(len(moves))], 0
	}
	s := NewSearcher()
	var best dt.Move
	bestScore := 0.0
	// Iterative deepening; TT and history carry between iterations.
	for d := 1; d <= depth; d++ {
		ordered := b.GenerateLegalMoves()
		s.orderMoves(b, ordered, best, 0)
		alpha := math.Inf(-1)
		for _, m := range ordered {
			b.Make(m)
			score := -s.search(b, w, d-1, math.Inf(-1), -alpha, 1, true)
			b.Undo()
			if score > alpha {
				alpha = score
				best = m
				bestScore = score
			}
		}
	}
	return best, bestScore
}

// TD(lambda) self-play. Value = tanh(evalWhite/400). Eligibility
// traces over the sparse features; update toward the next position's
// value, and toward the game result at the end.
func trainGame(w *Weights, depth int, rng *rand.Rand, lr, lambda, epsilon float64) float64 {
	b := dt.ParseFen(dt.Startpos)
	var traces [6][64]float64
	prevValue := math.Tanh(evalWhite(&b, w) / 400)
	for ply := 0; ply < 300; ply++ {
		moves := b.GenerateLegalMoves()
		if len(moves) == 0 || b.Halfmoveclock >= 100 {
			result := 0.0
			if len(moves) == 0 && b.OurKingInCheck() {
				if b.Wtomove {
					result = -1
				} else {
					result = 1
				}
			}
			tdUpdate(w, &traces, result-prevValue, lr)
			return result
		}
		m, _ := bestMove(&b, w, depth, rng, epsilon)
		// Decay traces, add current features scaled by derivative.
		deriv := (1 - prevValue*prevValue) / 400
		for p := 0; p < 6; p++ {
			for sq := 0; sq < 64; sq++ {
				traces[p][sq] *= lambda
			}
		}
		for _, f := range features(&b) {
			traces[f[0]/64][f[0]%64] += float64(f[1]) * deriv
		}
		b.Make(m)
		value := math.Tanh(evalWhite(&b, w) / 400)
		tdUpdate(w, &traces, value-prevValue, lr)
		prevValue = value
	}
	tdUpdate(w, &traces, 0-prevValue, lr)
	return 0
}

func tdUpdate(w *Weights, traces *[6][64]float64, delta, lr float64) {
	for p := 0; p < 6; p++ {
		for sq := 0; sq < 64; sq++ {
			if traces[p][sq] != 0 {
				w[p][sq] += lr * delta * traces[p][sq] * 400
			}
		}
	}
}

func saveWeights(path string, w *Weights) error {
	data, err := json.Marshal(w)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func loadWeights(path string) (Weights, error) {
	w := initialWeights()
	data, err := os.ReadFile(path)
	if err != nil {
		return w, err
	}
	err = json.Unmarshal(data, &w)
	return w, err
}

func train(games, depth, workers int, out string) {
	base := initialWeights()
	if existing, err := loadWeights(out); err == nil {
		base = existing
		fmt.Println("continuing from", out)
	}
	start := time.Now()
	per := games / workers
	results := make([]Weights, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			w := base
			rng := rand.New(rand.NewSource(time.Now().UnixNano() + int64(id)*7919))
			for g := 0; g < per; g++ {
				eps := 0.15 * (1 - float64(g)/float64(per)) // explore early
				trainGame(&w, depth, rng, 0.2, 0.8, eps)
			}
			results[id] = w
		}(i)
	}
	wg.Wait()
	var merged Weights
	for p := 0; p < 6; p++ {
		for sq := 0; sq < 64; sq++ {
			sum := 0.0
			for i := range results {
				sum += results[i][p][sq]
			}
			merged[p][sq] = sum / float64(workers)
		}
	}
	if err := saveWeights(out, &merged); err != nil {
		fmt.Println("save failed:", err)
		return
	}
	fmt.Printf("trained %d games depth %d on %d workers in %s, saved %s\n",
		per*workers, depth, workers, time.Since(start).Round(time.Second), out)
	printWeights(&merged)
}

func printWeights(w *Weights) {
	names := []string{"pawn", "knight", "bishop", "rook", "queen", "king"}
	for p := 0; p < 6; p++ {
		min, max, sum := math.Inf(1), math.Inf(-1), 0.0
		for sq := 0; sq < 64; sq++ {
			v := w[p][sq]
			min, max, sum = math.Min(min, v), math.Max(max, v), sum+v
		}
		fmt.Printf("%s mean %.0f range %.0f..%.0f\n", names[p], sum/64, min, max)
	}
}

// match plays weights A vs weights B, alternating colours.
func match(a, b *Weights, games, depth int) {
	rng := rand.New(rand.NewSource(42))
	score := 0.0
	for g := 0; g < games; g++ {
		board := dt.ParseFen(dt.Startpos)
		aWhite := g%2 == 0
		result := 0.0
		for ply := 0; ply < 300; ply++ {
			moves := board.GenerateLegalMoves()
			if len(moves) == 0 {
				if board.OurKingInCheck() {
					if board.Wtomove {
						result = -1
					} else {
						result = 1
					}
				}
				break
			}
			if board.Halfmoveclock >= 100 {
				break
			}
			w := b
			if board.Wtomove == aWhite {
				w = a
			}
			m, _ := bestMove(&board, w, depth, rng, 0.02)
			board.Make(m)
		}
		if aWhite {
			score += (result + 1) / 2
		} else {
			score += (1 - result) / 2
		}
	}
	fmt.Printf("A scored %.1f/%d (%.0f%%)\n", score, games, 100*score/float64(games))
}

func uci(weightsPath string, depth int) {
	w, _ := loadWeights(weightsPath)
	board := dt.ParseFen(dt.Startpos)
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	scanner := bufio.NewScanner(os.Stdin)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		switch fields[0] {
		case "uci":
			fmt.Println("id name rlchess")
			fmt.Println("id author Muse")
			fmt.Println("uciok")
		case "isready":
			fmt.Println("readyok")
		case "position":
			board = parsePosition(fields)
		case "go":
			m, score := bestMove(&board, &w, depth, rng, 0)
			fmt.Printf("info score cp %.0f\n", score)
			fmt.Println("bestmove", m.String())
		case "quit":
			return
		}
	}
}

func parsePosition(fields []string) dt.Board {
	board := dt.ParseFen(dt.Startpos)
	i := 1
	if i < len(fields) && fields[i] == "fen" {
		end := i + 1
		for end < len(fields) && fields[end] != "moves" {
			end++
		}
		board = dt.ParseFen(strings.Join(fields[i+1:end], " "))
		i = end
	} else if i < len(fields) && fields[i] == "startpos" {
		i++
	}
	if i < len(fields) && fields[i] == "moves" {
		for _, uciMove := range fields[i+1:] {
			for _, m := range board.GenerateLegalMoves() {
				if m.String() == uciMove {
					board.Make(m)
					break
				}
			}
		}
	}
	return board
}

func main() {
	args := os.Args[1:]
	cmd := "uci"
	if len(args) > 0 {
		cmd = args[0]
	}
	arg := func(i int, def int) int {
		if len(args) > i {
			if v, err := strconv.Atoi(args[i]); err == nil {
				return v
			}
		}
		return def
	}
	switch cmd {
	case "train":
		train(arg(1, 400), arg(2, 2), arg(3, 4), "weights.json")
	case "match":
		trained, err := loadWeights("weights.json")
		if err != nil {
			fmt.Println("no weights.json yet, run train first")
			return
		}
		fresh := initialWeights()
		match(&trained, &fresh, arg(1, 40), arg(2, 3))
	case "evolve":
		evolve(arg(1, 10), arg(2, 16), arg(3, 8), arg(4, 1000), 4, "net.json")
	case "symmatch":
		symMatch()
	case "aspcheck":
		aspCheck()
	case "laddercheck":
		ladderCheck()
	case "shard":
		shardGames(arg(1, 31), arg(2, 15), int64(arg(3, 105000)), arg(4, 8))
	case "ladder":
		sprtLadder(arg(1, 1), arg(2, 0), int64(arg(3, 101000)), arg(4, 0), arg(5, 0), arg(6, 0), arg(7, 0))
	case "sprtasp":
		sprtAsp()
	case "sprtsym":
		sprtSym()
	case "symcheck":
		symCheck()
	case "symbench":
		symBench()
	case "symtime":
		symTimeMatch(arg(1, 850), int64(arg(2, 62000)))
	case "tdexp":
		tdExp()
	case "tdbig":
		tdBig()
	case "tdwdl":
		tdWDL()
	case "netmatch":
		netMatch(arg(1, 40), arg(2, 1000))
	case "uci":
		uci("weights.json", arg(1, 4))
	default:
		fmt.Println("usage: rlchess [train games depth workers | match games depth | uci depth]")
	}
}
