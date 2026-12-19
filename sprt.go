package main

import (
	"fmt"
	"math"
	"math/rand"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

// bestMoveTimed: iterative deepening until the deadline.
func bestMoveTimed(b *dt.Board, n *Net, budget time.Duration) dt.Move {
	s := NewSearcher()
	s.deadline = time.Now().Add(budget).UnixNano()
	var best dt.Move
	for d := 1; d <= 30; d++ {
		ordered := b.GenerateLegalMoves()
		s.orderMoves(b, ordered, best, 0)
		alpha := math.Inf(-1)
		var iterBest dt.Move
		for _, m := range ordered {
			b.Make(m)
			score := -s.searchNet(b, n, d-1, math.Inf(-1), -alpha, 1, true)
			b.Undo()
			if score > alpha {
				alpha = score
				iterBest = m
			}
		}
		if time.Now().UnixNano() > s.deadline {
			break
		}
		best = iterBest
	}
	if best == 0 {
		moves := b.GenerateLegalMoves()
		if len(moves) > 0 {
			best = moves[0]
		}
	}
	return best
}

// playTimedGame: a vs b at 8s+0.08s. Returns score for a: 1, 0.5, 0.
func playTimedGame(a, b *Net, aWhite bool, rng *rand.Rand) float64 {
	board := dt.ParseFen(dt.Startpos)
	clock := [2]float64{8, 8} // white, black seconds
	for ply := 0; ply < 400; ply++ {
		moves := board.GenerateLegalMoves()
		if len(moves) == 0 {
			if board.OurKingInCheck() {
				whiteLost := board.Wtomove
				if whiteLost == aWhite {
					return 0
				}
				return 1
			}
			return 0.5
		}
		if board.Halfmoveclock >= 100 {
			return 0.5
		}
		side := 1
		if board.Wtomove {
			side = 0
		}
		var m dt.Move
		if ply < 6 {
			m = moves[rng.Intn(len(moves))]
		} else {
			net := b
			if board.Wtomove == aWhite {
				net = a
			}
			budget := clock[side]/25 + 0.08
			if budget > clock[side]/3 {
				budget = clock[side] / 3
			}
			if budget < 0.005 {
				budget = 0.005
			}
			start := time.Now()
			m = bestMoveTimed(&board, net, time.Duration(budget*float64(time.Second)))
			clock[side] -= time.Since(start).Seconds()
			clock[side] += 0.08
			if clock[side] <= 0 {
				if (side == 0) == aWhite {
					return 0
				}
				return 1
			}
		}
		board.Make(m)
	}
	return 0.5
}

// SPRT [elo0, elo1], alpha=beta=0.05, trinomial LLR via normal approx
// on score with empirical variance (standard fishtest-style approx).
func sprtLLR(w, d, l int, elo0, elo1 float64) float64 {
	n := float64(w + d + l)
	if n == 0 {
		return 0
	}
	pw, pd, pl := float64(w)/n, float64(d)/n, float64(l)/n
	score := pw + pd/2
	variance := pw*(1-score)*(1-score) + pd*(0.5-score)*(0.5-score) + pl*score*score
	if variance <= 0 {
		return 0
	}
	s0 := 1 / (1 + math.Pow(10, -elo0/400))
	s1 := 1 / (1 + math.Pow(10, -elo1/400))
	return n * (s1 - s0) * (2*score - s0 - s1) / (2 * variance)
}

func sprtSym() {
	plain, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	sym := plain.clone()
	sym.Sym = true
	w, d, l := 261, 47, 132 // resumed after runtime restart
	seed := int64(81000)
	start := time.Now()
	for batch := 55; ; batch++ {
		const games = 8
		results := make(chan float64, games)
		var wg sync.WaitGroup
		for g := 0; g < games; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				rng := rand.New(rand.NewSource(seed + int64((batch*games+g)/2)))
				results <- playTimedGame(sym, plain, g%2 == 0, rng)
			}(g)
		}
		wg.Wait()
		close(results)
		for s := range results {
			switch s {
			case 1:
				w++
			case 0.5:
				d++
			default:
				l++
			}
		}
		n := w + d + l
		llr := sprtLLR(w, d, l, 0, 5)
		score := (float64(w) + float64(d)/2) / float64(n)
		elo := -400 * math.Log10(1/score-1)
		fmt.Printf("games %d W%d D%d L%d score %.1f%% elo %+.1f LLR %.2f (bounds -2.94..2.94) elapsed %s\n",
			n, w, d, l, score*100, elo, llr, time.Since(start).Round(time.Second))
		if llr >= 2.94 {
			fmt.Println("SPRT [0,5] PASSED: symmetrised eval is a gainer at 8s+0.08s")
			return
		}
		if llr <= -2.94 {
			fmt.Println("SPRT [0,5] FAILED: no evidence symmetrised eval gains >=0 Elo at 8s+0.08s")
			return
		}
		if n >= 4000 {
			fmt.Println("SPRT inconclusive at 4000 games cap")
			return
		}
	}
}
