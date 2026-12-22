package main

import (
	"fmt"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

var (
	statAspFails   atomic.Int64
	statResearches atomic.Int64
	statTimeouts   atomic.Int64
	statCrashes    atomic.Int64
	statMaxNodes   atomic.Int64
	statMoves      atomic.Int64
	statTotalNodes atomic.Int64
)

func rootSearch(s *Searcher, b *dt.Board, n *Net, depth int, alpha, beta float64, prevBest dt.Move) (dt.Move, float64) {
	ordered := b.GenerateLegalMoves()
	s.orderMoves(b, ordered, prevBest, 0)
	best := prevBest
	for i, m := range ordered {
		b.Make(m)
		var score float64
		if i == 0 {
			score = -s.searchNet(b, n, depth-1, -beta, -alpha, 1, true)
		} else {
			score = -s.searchNet(b, n, depth-1, -alpha-1, -alpha, 1, true)
			if score > alpha && score < beta {
				score = -s.searchNet(b, n, depth-1, -beta, -alpha, 1, true)
			}
		}
		b.Undo()
		if s.stopped {
			break
		}
		if score > alpha {
			alpha = score
			best = m
			if alpha >= beta {
				break
			}
		}
	}
	return best, alpha
}

func bestMoveAsp(b *dt.Board, n *Net, budget time.Duration) dt.Move {
	s := NewSearcher()
	f := n.feat()
	s.useHistory, s.useKillers = f.History, f.Killers
	if f.FixedTT {
		s.enableFixedTT()
	}
	start := time.Now()
	s.deadline = start.Add(budget).UnixNano()
	var best dt.Move
	prevScore := 0.0
	for d := 1; d <= 30; d++ {
		if d > 1 && time.Since(start) > budget/2 {
			break
		}
		alpha, beta := math.Inf(-1), math.Inf(1)
		window := 25.0
		if n.Asp && d >= 4 {
			alpha, beta = prevScore-window, prevScore+window
		}
		for {
			iterBest, score := rootSearch(s, b, n, d, alpha, beta, best)
			if time.Now().UnixNano() > s.deadline {
				goto done
			}
			if n.Asp && d >= 4 && score <= alpha {
				statAspFails.Add(1)
				statResearches.Add(1)
				window *= 4
				alpha = prevScore - window
				if window > 800 {
					alpha = math.Inf(-1)
				}
				continue
			}
			if n.Asp && d >= 4 && score >= beta {
				statAspFails.Add(1)
				statResearches.Add(1)
				window *= 4
				beta = prevScore + window
				if window > 800 {
					beta = math.Inf(1)
				}
				continue
			}
			best = iterBest
			prevScore = score
			break
		}
	}
done:
	elapsed := time.Since(start)
	statMoves.Add(1)
	statTotalNodes.Add(s.nodes)
	for {
		cur := statMaxNodes.Load()
		if s.nodes <= cur || statMaxNodes.CompareAndSwap(cur, s.nodes) {
			break
		}
	}
	if elapsed > budget*2 && budget > 10*time.Millisecond {
		statTimeouts.Add(1)
	}
	if best == 0 {
		moves := b.GenerateLegalMoves()
		if len(moves) > 0 {
			best = moves[0]
		}
	}
	return best
}

func sprtAsp() {
	plain, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	asp := plain.clone()
	asp.Asp = true
	w, d, l := 954, 196, 962 // resumed after runtime restart at 2112 games
	seed := int64(91000)
	start := time.Now()
	for batch := 264; ; batch++ {
		const games = 8
		results := make(chan float64, games)
		var wg sync.WaitGroup
		for g := 0; g < games; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				defer func() {
					if r := recover(); r != nil {
						statCrashes.Add(1)
						fmt.Println("CRASH recovered:", r)
						results <- 0.5
					}
				}()
				rng := rand.New(rand.NewSource(seed + int64((batch*games+g)/2)))
				results <- playTimedGameAsp(asp, plain, g%2 == 0, rng, "")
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
		fmt.Printf("games %d W%d D%d L%d score %.1f%% elo %+.1f LLR %.2f (bounds -2.94..2.94) aspFails %d researches %d timeouts %d crashes %d maxNodes %d avgNodes %d elapsed %s\n",
			n, w, d, l, score*100, elo, llr, statAspFails.Load(), statResearches.Load(),
			statTimeouts.Load(), statCrashes.Load(), statMaxNodes.Load(),
			statTotalNodes.Load()/max(statMoves.Load(), 1), time.Since(start).Round(time.Second))
		if llr >= 2.94 {
			fmt.Println("SPRT [0,5] PASSED: aspiration windows are a gainer at 8s+0.08s")
			return
		}
		if llr <= -2.94 {
			fmt.Println("SPRT [0,5] FAILED: no evidence aspiration windows gain >=0 Elo at 8s+0.08s")
			return
		}
		if n >= 10000 {
			fmt.Println("SPRT inconclusive at 10000 games cap")
			return
		}
	}
}

// playTimedGameAsp is playTimedGame with the aspiration-aware root.
// Non-empty fen starts from that position (UHO book) with no random
// opening plies; empty fen keeps the legacy 6 random plies.
func playTimedGameAsp(a, b *Net, aWhite bool, rng *rand.Rand, fen string) float64 {
	startFen := dt.Startpos
	if fen != "" {
		startFen = fen
	}
	board := dt.ParseFen(startFen)
	clock := [2]float64{8, 8}
	for ply := 0; ply < 400; ply++ {
		moves := board.GenerateLegalMoves()
		if len(moves) == 0 {
			if board.OurKingInCheck() {
				if board.Wtomove == aWhite {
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
		if fen == "" && ply < 6 {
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
			m = bestMoveAsp(&board, net, time.Duration(budget*float64(time.Second)))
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

func aspCheck() {
	n, _ := loadNet("td-next-lr0.06.json")
	rng := rand.New(rand.NewSource(3))
	mismatch := 0
	for g := 0; g < 20; g++ {
		board := dt.ParseFen(dt.Startpos)
		for ply := 0; ply < 40; ply++ {
			moves := board.GenerateLegalMoves()
			if len(moves) == 0 {
				break
			}
			if ply >= 10 && ply%5 == 0 {
				for _, depth := range []int{4, 5, 6} {
					s1 := NewSearcher()
					b1, sc1 := rootSearch(s1, &board, n, depth, math.Inf(-1), math.Inf(1), 0)
					// aspiration around sc1 offset by -100, 0, +100
					for _, off := range []float64{-100, 0, 100} {
						s2 := NewSearcher()
						alpha, beta := sc1+off-25, sc1+off+25
						window := 25.0
						var b2 dt.Move
						var sc2 float64
						for {
							b2, sc2 = rootSearch(s2, &board, n, depth, alpha, beta, b1)
							if sc2 <= alpha {
								window *= 4
								alpha = sc1 + off - window
								if window > 800 {
									alpha = math.Inf(-1)
								}
								continue
							}
							if sc2 >= beta {
								window *= 4
								beta = sc1 + off + window
								if window > 800 {
									beta = math.Inf(1)
								}
								continue
							}
							break
						}
						if math.Abs(sc1-sc2) > 1e-6 {
							mismatch++
							fmt.Printf("MISMATCH depth %d off %.0f full %.2f asp %.2f moves %v %v\n", depth, off, sc1, sc2, b1, b2)
						}
					}
				}
			}
			board.Make(moves[rng.Intn(len(moves))])
		}
	}
	fmt.Println("aspCheck mismatches:", mismatch)
}
