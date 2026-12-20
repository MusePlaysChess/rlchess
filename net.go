package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"os"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

// A tiny neural evaluation: 768 piece-square inputs, one hidden layer,
// one output. No hand-written features; hidden units learn whatever
// interactions self-play rewards. Trained by evolution strategies:
// perturb the weights, play matches, move toward what wins.
const hidden = 16
const inputs = 768

type Net struct {
	W1   [hidden][inputs]float64
	B1   [hidden]float64
	W2   [hidden]float64
	B2   float64
	Sym  bool      `json:"-"`
	Asp  bool      `json:"-"`
	Feat *Features `json:"-"` // nil = legacy full stack
}

func newNet(rng *rand.Rand) *Net {
	n := &Net{}
	for h := 0; h < hidden; h++ {
		for i := 0; i < inputs; i++ {
			n.W1[h][i] = rng.NormFloat64() * 0.02
		}
		n.W2[h] = rng.NormFloat64() * 0.1
	}
	// Seed material values into the output through one hidden unit so
	// the untrained net at least values pieces roughly correctly.
	// Input layout: piece 0..5 white pawn..king, 6..11 black.
	material := [6]float64{1, 3.2, 3.3, 5, 9.5, 0}
	for p := 0; p < 6; p++ {
		for sq := 0; sq < 64; sq++ {
			n.W1[0][p*64+sq] = material[p] * 0.1
			n.W1[0][(p+6)*64+sq] = -material[p] * 0.1
		}
	}
	n.W2[0] = 1
	return n
}

// evalNet returns centipawns from White's perspective. No allocation:
// accumulators are built directly from the bitboards.
func (n *Net) evalNet(b *dt.Board) float64 {
	if n.Sym {
		// Allocation-free symmetrised eval: (f(pos) - f(mirror)) / 2,
		// both accumulators built in one pass over the bitboards.
		var acc, macc [hidden]float64
		for h := 0; h < hidden; h++ {
			acc[h] = n.B1[h]
			macc[h] = n.B1[h]
		}
		for side, white := range []bool{true, false} {
			for piece, bb := range pieceBitboards(b, white) {
				base := (side*6 + piece) * 64
				mbase := ((1-side)*6 + piece) * 64
				for bb != 0 {
					sq := bits.TrailingZeros64(bb)
					bb &= bb - 1
					idx := base + sq
					midx := mbase + (sq ^ 56)
					for h := 0; h < hidden; h++ {
						acc[h] += n.W1[h][idx]
						macc[h] += n.W1[h][midx]
					}
				}
			}
		}
		out, mout := n.B2, n.B2
		for h := 0; h < hidden; h++ {
			if acc[h] > 0 {
				out += n.W2[h] * acc[h]
			}
			if macc[h] > 0 {
				mout += n.W2[h] * macc[h]
			}
		}
		return (out - mout) / 2 * 100
	}
	var acc [hidden]float64
	for h := 0; h < hidden; h++ {
		acc[h] = n.B1[h]
	}
	for side, white := range []bool{true, false} {
		for piece, bb := range pieceBitboards(b, white) {
			base := (side*6 + piece) * 64
			for bb != 0 {
				sq := bits.TrailingZeros64(bb)
				bb &= bb - 1
				idx := base + sq
				for h := 0; h < hidden; h++ {
					acc[h] += n.W1[h][idx]
				}
			}
		}
	}
	out := n.B2
	for h := 0; h < hidden; h++ {
		if acc[h] > 0 {
			out += n.W2[h] * acc[h]
		}
	}
	return out * 100
}

func (n *Net) clone() *Net {
	c := *n
	return &c
}

func (n *Net) save(path string) error {
	data, err := json.Marshal(n)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

func loadNet(path string) (*Net, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	n := &Net{}
	err = json.Unmarshal(data, n)
	return n, err
}

// playGame plays net A vs net B at fixed depth; returns result from
// White's perspective: 1, 0, -1. aWhite says whether A has White.
func playGame(a, b *Net, aWhite bool, depth int, rng *rand.Rand) float64 {
	board := dt.ParseFen(dt.Startpos)
	for ply := 0; ply < 300; ply++ {
		moves := board.GenerateLegalMoves()
		if len(moves) == 0 {
			if board.OurKingInCheck() {
				if board.Wtomove {
					return -1
				}
				return 1
			}
			return 0
		}
		if board.Halfmoveclock >= 100 {
			return 0
		}
		net := b
		if board.Wtomove == aWhite {
			net = a
		}
		var m dt.Move
		if ply < 6 {
			m = moves[rng.Intn(len(moves))]
		} else {
			m = bestMoveNet(&board, net, depth, rng)
		}
		board.Make(m)
	}
	return 0
}

func bestMoveNet(b *dt.Board, n *Net, nodeLimit int, rng *rand.Rand) dt.Move {
	s := NewSearcher()
	s.limit = int64(nodeLimit)
	var best dt.Move
	for d := 1; d <= 12; d++ {
		ordered := b.GenerateLegalMoves()
		s.orderMoves(b, ordered, best, 0)
		alpha := math.Inf(-1)
		for _, m := range ordered {
			b.Make(m)
			score := -s.searchNet(b, n, d-1, math.Inf(-1), -alpha, 1, true)
			b.Undo()
			if score > alpha {
				alpha = score
				best = m
			}
		}
		if s.nodes >= int64(nodeLimit) {
			break
		}
	}
	return best
}

func (s *Searcher) searchNet(b *dt.Board, n *Net, depth int, alpha, beta float64, ply int, allowNull bool) float64 {
	if s.stopped || (s.limit > 0 && s.nodes >= s.limit) || (s.deadline > 0 && s.nodes&1023 == 0 && time.Now().UnixNano() > s.deadline) {
		if s.deadline > 0 && time.Now().UnixNano() > s.deadline {
			s.stopped = true
		}
		v := n.evalNet(b)
		if b.Wtomove {
			return v
		}
		return -v
	}
	if depth <= 0 {
		return s.qsearchNet(b, n, alpha, beta, ply)
	}
	s.nodes++
	feat := n.feat()
	inCheck := b.OurKingInCheck()
	if inCheck && feat.CheckExt {
		depth++
	}
	alphaOrig := alpha
	var ttMove dt.Move
	if feat.TT {
		if e, ok := s.ttProbe(b.Hash()); ok {
			ttMove = e.move
			if feat.TTCutoff && e.depth >= depth && ply > 0 {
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
	}
	evalDone := false
	evalVal := 0.0
	evalSideNet := func() float64 {
		if !evalDone {
			v := n.evalNet(b)
			if b.Wtomove {
				evalVal = v
			} else {
				evalVal = -v
			}
			evalDone = true
		}
		return evalVal
	}
	// Reverse futility pruning (ladder step 9, new).
	if feat.RFP && !inCheck && depth <= 8 && beta < mateScore/2 {
		if ev := evalSideNet(); ev-80*float64(depth) >= beta {
			return ev
		}
	}
	if feat.NMP && allowNull && !inCheck && depth >= 3 && hasNonPawnMaterial(b) && evalSideNet() >= beta {
		b.MakeNullMove()
		score := -s.searchNet(b, n, depth-3, -beta, -beta+1, ply+1, false)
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
			score = -s.searchNet(b, n, depth-1, -beta, -alpha, ply+1, true)
		} else {
			reduction := 0
			if feat.LMR && depth >= 3 && i >= 3 && !isCapture && !inCheck {
				reduction = 1
				if i >= 8 {
					reduction = 2
				}
			}
			if feat.NoPVS && reduction == 0 {
				score = -s.searchNet(b, n, depth-1, -beta, -alpha, ply+1, true)
			} else {
				score = -s.searchNet(b, n, depth-1-reduction, -alpha-1, -alpha, ply+1, true)
			}
			if score > alpha && (reduction > 0 || score < beta) {
				score = -s.searchNet(b, n, depth-1, -beta, -alpha, ply+1, true)
			}
		}
		b.Undo()
		if s.stopped {
			break
		}
		if score > best {
			best = score
			bestMove = m
		}
		if score > alpha {
			alpha = score
		}
		if alpha >= beta {
			if !isCapture && ply < 128 && (feat.Killers || feat.History) {
				if feat.Killers && s.killers[ply][0] != m {
					s.killers[ply][1] = s.killers[ply][0]
					s.killers[ply][0] = m
				}
				if feat.History {
					s.history[side][m.From()][m.To()] += depth * depth
				}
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
	if feat.TT && !s.stopped {
		s.ttStore(b.Hash(), depth, best, flag, bestMove)
	}
	return best
}

func (s *Searcher) qsearchNet(b *dt.Board, n *Net, alpha, beta float64, ply int) float64 {
	s.nodes++
	if s.stopped || (s.deadline > 0 && s.nodes&1023 == 0 && time.Now().UnixNano() > s.deadline) {
		if s.deadline > 0 && time.Now().UnixNano() > s.deadline {
			s.stopped = true
		}
		v := n.evalNet(b)
		if b.Wtomove {
			return v
		}
		return -v
	}
	stand := n.evalNet(b)
	if !b.Wtomove {
		stand = -stand
	}
	if stand >= beta {
		return beta
	}
	if stand > alpha {
		alpha = stand
	}
	if ply > 12 || (s.limit > 0 && s.nodes >= s.limit) {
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
		score := -s.qsearchNet(b, n, -beta, -alpha, ply+1)
		b.Undo()
		if s.stopped {
			break
		}
		if score >= beta {
			return beta
		}
		if score > alpha {
			alpha = score
		}
	}
	return alpha
}

// Evolution strategies: antithetic perturbation pairs, fitness from
// short matches against the parent, gradient estimate update.
func evolve(generations, pairs, gamesPerPair, depth, workers int, path string) {
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	parent, err := loadNet(path)
	if err != nil {
		parent = newNet(rng)
		fmt.Println("starting fresh net", hidden, "hidden units")
	} else {
		fmt.Println("continuing from", path)
	}
	const sigma = 0.01
	const lr = 0.01
	baseline, err := loadNet("baseline.json")
	baselineElo := 0.0
	if err != nil {
		baseline = parent.clone()
		baseline.save("baseline.json")
		fmt.Println("baseline set to current net")
	}
	for gen := 1; gen <= generations; gen++ {
		start := time.Now()
		type result struct {
			seed    int64
			fitness float64 // plus perturbation score minus minus score
		}
		results := make([]result, pairs)
		seeds := make([]int64, pairs)
		for i := range seeds {
			seeds[i] = rng.Int63()
		}
		jobs := make(chan int, pairs)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for idx := range jobs {
					seed := seeds[idx]
					fit := 0.0
					for _, sign := range []float64{1, -1} {
						child := parent.clone()
						perturb(child, seed, sign*sigma)
						score := 0.0
						grng := rand.New(rand.NewSource(seed)) // paired: + and - children face identical random openings
						for g := 0; g < gamesPerPair; g++ {
							aWhite := g%2 == 0
							res := playGame(child, parent, aWhite, depth, grng)
							if aWhite {
								score += (res + 1) / 2
							} else {
								score += (1 - res) / 2
							}
						}
						fit += sign * (score/float64(gamesPerPair) - 0.5)
					}
					results[idx] = result{seed: seed, fitness: fit}
				}
			}()
		}
		for i := 0; i < pairs; i++ {
			jobs <- i
		}
		close(jobs)
		wg.Wait()
		// Gradient estimate: sum fitness * perturbation / (pairs * sigma)
		scale := lr / (float64(pairs) * sigma)
		for _, r := range results {
			applyPerturbation(parent, r.seed, scale*r.fitness)
		}
		if err := parent.save(path); err != nil {
			fmt.Println("save failed:", err)
		}
		avgFit := 0.0
		for _, r := range results {
			avgFit += math.Abs(r.fitness)
		}
		// Baseline match: is the parent actually getting stronger?
		const baselineGames = 20
		score := 0.0
		{
			type gameResult struct{ score float64 }
			results := make(chan float64, baselineGames)
			jobs := make(chan int, baselineGames)
			var bwg sync.WaitGroup
			for w := 0; w < workers; w++ {
				bwg.Add(1)
				go func() {
					defer bwg.Done()
					for g := range jobs {
						grng := rand.New(rand.NewSource(int64(gen*1000 + g)))
						aWhite := g%2 == 0
						res := playGame(parent, baseline, aWhite, depth, grng)
						if aWhite {
							results <- (res + 1) / 2
						} else {
							results <- (1 - res) / 2
						}
					}
				}()
			}
			for g := 0; g < baselineGames; g++ {
				jobs <- g
			}
			close(jobs)
			bwg.Wait()
			close(results)
			for s := range results {
				score += s
			}
		}
		pct := score / baselineGames
		elo := 0.0
		if pct > 0 && pct < 1 {
			elo = -400 * math.Log10(1/pct-1)
		} else if pct >= 1 {
			elo = 800
		} else {
			elo = -800
		}
		fmt.Printf("gen %d: %d pairs x %d games %d nodes/move in %s, mean |fitness| %.3f, vs baseline %.1f/%d (%+.0f Elo, cumulative %+.0f)\n",
			gen, pairs, gamesPerPair*2, depth, time.Since(start).Round(time.Second), avgFit/float64(pairs), score, baselineGames, elo, baselineElo+elo)
		if elo > 400 {
			baselineElo += elo
			baseline = parent.clone()
			baseline.save("baseline.json")
			fmt.Printf("baseline replaced at gen %d, cumulative Elo %+.0f\n", gen, baselineElo)
		}
	}
}

func perturb(n *Net, seed int64, amount float64) {
	rng := rand.New(rand.NewSource(seed))
	for h := 0; h < hidden; h++ {
		for i := 0; i < inputs; i++ {
			n.W1[h][i] += amount * rng.NormFloat64()
		}
		n.B1[h] += amount * rng.NormFloat64()
		n.W2[h] += amount * rng.NormFloat64()
	}
	n.B2 += amount * rng.NormFloat64()
}

func applyPerturbation(n *Net, seed int64, amount float64) {
	perturb(n, seed, amount)
}

func netMatch(games, depth int) {
	trained, err := loadNet("net.json")
	if err != nil {
		fmt.Println("no net.json yet")
		return
	}
	fresh := newNet(rand.New(rand.NewSource(1)))
	rng := rand.New(rand.NewSource(42))
	score := 0.0
	for g := 0; g < games; g++ {
		aWhite := g%2 == 0
		res := playGame(trained, fresh, aWhite, depth, rng)
		if aWhite {
			score += (res + 1) / 2
		} else {
			score += (1 - res) / 2
		}
	}
	fmt.Printf("trained net scored %.1f/%d (%.0f%%) vs fresh net\n", score, games, 100*score/float64(games))
}
