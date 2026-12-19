package main

// TD(lambda) backprop prototype for the 768->16->1 net, scratch copy only.
// Value v = tanh(raw/3), raw = net output in pawn units (evalNet/100),
// from White's perspective. Eligibility traces over all parameters,
// updated after every ply toward the next position's value, and toward
// the game result at the end. Moves come from the same search the ES
// games use, at a smaller node budget, after 6 random opening plies.

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

type traces struct {
	w1 [hidden][inputs]float64
	b1 [hidden]float64
	w2 [hidden]float64
	b2 float64
}

func (t *traces) decay(l float64) {
	for h := 0; h < hidden; h++ {
		for i := 0; i < inputs; i++ {
			t.w1[h][i] *= l
		}
		t.b1[h] *= l
		t.w2[h] *= l
	}
	t.b2 *= l
}

// forward returns value and caches activations for the gradient.
func forward(n *Net, b *dt.Board) (v float64, acc [hidden]float64, active []int) {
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
				active = append(active, idx)
				for h := 0; h < hidden; h++ {
					acc[h] += n.W1[h][idx]
				}
			}
		}
	}
	raw := n.B2
	for h := 0; h < hidden; h++ {
		if acc[h] > 0 {
			raw += n.W2[h] * acc[h]
		}
	}
	return math.Tanh(raw / 3), acc, active
}

func (t *traces) addGrad(n *Net, v float64, acc [hidden]float64, active []int) {
	f := (1 - v*v) / 3
	for h := 0; h < hidden; h++ {
		if acc[h] > 0 {
			t.w2[h] += f * acc[h]
			g := f * n.W2[h]
			t.b1[h] += g
			for _, idx := range active {
				t.w1[h][idx] += g
			}
		}
	}
	t.b2 += f
}

func (n *Net) applyTraces(t *traces, step float64) {
	for h := 0; h < hidden; h++ {
		for i := 0; i < inputs; i++ {
			n.W1[h][i] += step * t.w1[h][i]
		}
		n.B1[h] += step * t.b1[h]
		n.W2[h] += step * t.w2[h]
	}
	n.B2 += step * t.b2
}

// tdGame plays one self-play game, training n in place.
func tdGame(n *Net, nodes int, lr, lambda float64, rng *rand.Rand) {
	board := dt.ParseFen(dt.Startpos)
	tr := &traces{}
	v, acc, active := forward(n, &board)
	for ply := 0; ply < 300; ply++ {
		moves := board.GenerateLegalMoves()
		if len(moves) == 0 || board.Halfmoveclock >= 100 {
			result := 0.0
			if len(moves) == 0 && board.OurKingInCheck() {
				if board.Wtomove {
					result = -1
				} else {
					result = 1
				}
			}
			tr.decay(lambda)
			tr.addGrad(n, v, acc, active)
			n.applyTraces(tr, lr*(result-v))
			return
		}
		var m dt.Move
		if ply < 6 {
			m = moves[rng.Intn(len(moves))]
		} else {
			m = bestMoveNet(&board, n, nodes, rng)
		}
		board.Make(m)
		vNext, accNext, activeNext := forward(n, &board)
		tr.decay(lambda)
		tr.addGrad(n, v, acc, active)
		n.applyTraces(tr, lr*(vNext-v))
		v, acc, active = vNext, accNext, activeNext
	}
}

func averageNets(nets []*Net) *Net {
	out := &Net{}
	k := float64(len(nets))
	for _, n := range nets {
		for h := 0; h < hidden; h++ {
			for i := 0; i < inputs; i++ {
				out.W1[h][i] += n.W1[h][i] / k
			}
			out.B1[h] += n.B1[h] / k
			out.W2[h] += n.W2[h] / k
		}
		out.B2 += n.B2 / k
	}
	return out
}

// tdTrain: rounds of parallel self-play, weights averaged each round.
func tdTrain(start *Net, rounds, gamesPerWorker, nodes int, lr, lambda float64, seed int64) *Net {
	parent := start.clone()
	for r := 0; r < rounds; r++ {
		nets := make([]*Net, 4)
		var wg sync.WaitGroup
		for w := 0; w < 4; w++ {
			nets[w] = parent.clone()
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				rng := rand.New(rand.NewSource(seed + int64(r*100+w)))
				for g := 0; g < gamesPerWorker; g++ {
					tdGame(nets[w], nodes, lr, lambda, rng)
				}
			}(w)
		}
		wg.Wait()
		parent = averageNets(nets)
	}
	return parent
}

// pairedMatch: a vs b, colours alternate, opening seed shared per pair.
func pairedMatch(a, b *Net, games, nodes int, seed int64) float64 {
	type res struct{ s float64 }
	ch := make(chan float64, games)
	jobs := make(chan int, games)
	var wg sync.WaitGroup
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for g := range jobs {
				rng := rand.New(rand.NewSource(seed + int64(g/2)))
				aWhite := g%2 == 0
				r := playGame(a, b, aWhite, nodes, rng)
				if aWhite {
					ch <- (r + 1) / 2
				} else {
					ch <- (1 - r) / 2
				}
			}
		}()
	}
	for g := 0; g < games; g++ {
		jobs <- g
	}
	close(jobs)
	wg.Wait()
	close(ch)
	score := 0.0
	for s := range ch {
		score += s
	}
	return score
}

func tdPrototype() {
	baseline, err := loadNet("baseline.json")
	if err != nil {
		fmt.Println("no baseline.json")
		return
	}
	// Sanity: gradient check on one position, numeric vs analytic for W2[0], B2.
	{
		n := baseline.clone()
		board := dt.ParseFen(dt.Startpos)
		v, acc, active := forward(n, &board)
		tr := &traces{}
		tr.addGrad(n, v, acc, active)
		eps := 1e-6
		n.B2 += eps
		v2, _, _ := forward(n, &board)
		n.B2 -= eps
		fmt.Printf("grad check B2: analytic %.6f numeric %.6f\n", tr.b2, (v2-v)/eps)
	}
	for _, lr := range []float64{0.003, 0.01, 0.03} {
		start := time.Now()
		td := tdTrain(baseline, 4, 125, 200, lr, 0.7, 7) // 2000 games
		score := pairedMatch(td, baseline, 40, 1000, 1000)
		fmt.Printf("lr %.3f: 2000 TD games in %s, vs baseline %.1f/40 at 1000 nodes\n",
			lr, time.Since(start).Round(time.Second), score)
		td.save(fmt.Sprintf("td-lr%g.json", lr))
	}
}

func tdMatchFile(path string) {
	a, err1 := loadNet(path)
	b, err2 := loadNet("baseline.json")
	if err1 != nil || err2 != nil {
		fmt.Println("load failed", err1, err2)
		return
	}
	fmt.Printf("%s vs baseline: %.1f/100 at 1000 nodes (seed 5000)\n", path, pairedMatch(a, b, 100, 1000, 5000))
}
func tdOne(lr float64) {
	baseline, _ := loadNet("baseline.json")
	start := time.Now()
	td := tdTrain(baseline, 4, 125, 200, lr, 0.7, 7)
	score := pairedMatch(td, baseline, 40, 1000, 1000)
	fmt.Printf("lr %.3f: 2000 TD games in %s, vs baseline %.1f/40 at 1000 nodes\n", lr, time.Since(start).Round(time.Second), score)
	td.save(fmt.Sprintf("td-lr%g.json", lr))
}

// tdBig: larger-sample rerun. 10000 training games per lr, 500-game
// paired match vs baseline at 1000 nodes.
func tdBig() {
	baseline, err := loadNet("baseline.json")
	if err != nil {
		fmt.Println("no baseline.json")
		return
	}
	for _, lr := range []float64{0.003, 0.01, 0.03, 0.1} {
		start := time.Now()
		td := tdTrain(baseline, 20, 125, 200, lr, 0.7, 7) // 10000 games
		trainTime := time.Since(start).Round(time.Second)
		score := pairedMatch(td, baseline, 500, 1000, 9000)
		fmt.Printf("lr %.3f: 10000 TD games in %s, vs baseline %.1f/500 (%.1f%%) at 1000 nodes, total %s\n",
			lr, trainTime, score, score/5, time.Since(start).Round(time.Second))
		td.save(fmt.Sprintf("td-big-lr%g.json", lr))
	}
}

// tdContinue: scratch scaling check. Continue the 10k-game lr 0.03 net
// for another 20000 games (30k total), then 500-game paired matches
// against the frozen baseline and head-to-head against the 10k net,
// both at 1000 nodes/move with fresh opening seeds. Live engine untouched.
func tdContinue() {
	baseline, err1 := loadNet("baseline.json")
	tenK, err2 := loadNet("td-big-lr0.03.json")
	if err1 != nil || err2 != nil {
		fmt.Println("load failed", err1, err2)
		return
	}
	start := time.Now()
	td := tdTrain(tenK, 40, 125, 200, 0.03, 0.7, 4242) // +20000 games
	trainTime := time.Since(start).Round(time.Second)
	td.save("td-continue-lr0.03-30k.json")
	scoreBase := pairedMatch(td, baseline, 500, 1000, 13000)
	fmt.Printf("continued lr 0.03: +20000 TD games (30k total) in %s, vs baseline %.1f/500 (%.1f%%) at 1000 nodes\n",
		trainTime, scoreBase, scoreBase/5)
	scoreTenK := pairedMatch(td, tenK, 500, 1000, 17000)
	fmt.Printf("continued lr 0.03 vs 10k net head-to-head: %.1f/500 (%.1f%%) at 1000 nodes, total %s\n",
		scoreTenK, scoreTenK/5, time.Since(start).Round(time.Second))
}

func tdWDL() {
	a, _ := loadNet("td-continue-lr0.03-30k.json")
	b, _ := loadNet("baseline.json")
	w, d, l := 0, 0, 0
	type res struct{ s float64 }
	ch := make(chan float64, 500)
	jobs := make(chan int, 500)
	var wg sync.WaitGroup
	for wk := 0; wk < 4; wk++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for g := range jobs {
				rng := rand.New(rand.NewSource(13000 + int64(g/2)))
				aWhite := g%2 == 0
				r := playGame(a, b, aWhite, 1000, rng)
				if aWhite {
					ch <- (r + 1) / 2
				} else {
					ch <- (1 - r) / 2
				}
			}
		}()
	}
	for g := 0; g < 500; g++ {
		jobs <- g
	}
	close(jobs)
	wg.Wait()
	close(ch)
	for s := range ch {
		switch s {
		case 1:
			w++
		case 0.5:
			d++
		default:
			l++
		}
	}
	fmt.Printf("30k net vs baseline: W%d D%d L%d, score %.1f/500\n", w, d, l, float64(w)+float64(d)/2)
}

// tdExp: continuation experiments from the 30k baseline.
// Each arm: 20000 TD games at 200 nodes, 500-game paired match vs
// baseline at 1000 nodes, fresh seed.
func tdExp() {
	baseline, err := loadNet("baseline.json")
	if err != nil {
		fmt.Println("no baseline.json")
		return
	}
	for _, lr := range []float64{0.06} {
		start := time.Now()
		td := tdTrain(baseline, 40, 125, 200, lr, 0.7, 23) // 20000 games
		trainTime := time.Since(start).Round(time.Second)
		score := pairedMatch(td, baseline, 500, 1000, 41000)
		fmt.Printf("continue lr %.3f: 20000 TD games in %s, vs baseline %.1f/500 (%.1f%%) at 1000 nodes, total %s\n",
			lr, trainTime, score, score/5, time.Since(start).Round(time.Second))
		td.save(fmt.Sprintf("td-next-lr%g.json", lr))
	}
}
