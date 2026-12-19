package main

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

// oldSym is last night's allocating formula, for verification only.
func oldSym(n *Net, b *dt.Board) float64 {
	var idxs, mir []int
	for side, white := range []bool{true, false} {
		for piece, bb := range pieceBitboards(b, white) {
			for bb != 0 {
				sq := bits.TrailingZeros64(bb)
				bb &= bb - 1
				idxs = append(idxs, (side*6+piece)*64+sq)
				mir = append(mir, ((1-side)*6+piece)*64+(sq^56))
			}
		}
	}
	return (evalIdx(n, idxs) - evalIdx(n, mir)) / 2
}

func symBench() {
	plain, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	sym := plain.clone()
	sym.Sym = true

	// Positions from self-play, same recipe as symCheck.
	rng := rand.New(rand.NewSource(7))
	var boards []dt.Board
	for g := 0; g < 60 && len(boards) < 2000; g++ {
		board := dt.ParseFen(dt.Startpos)
		for ply := 0; ply < 300; ply++ {
			moves := board.GenerateLegalMoves()
			if len(moves) == 0 || board.Halfmoveclock >= 100 {
				break
			}
			if ply >= 10 && ply%4 == 0 {
				boards = append(boards, board)
			}
			var m dt.Move
			if ply < 6 {
				m = moves[rng.Intn(len(moves))]
			} else {
				m = bestMoveNet(&board, plain, 200, rng)
			}
			board.Make(m)
		}
	}
	fmt.Printf("positions: %d\n", len(boards))

	// Verify fast sym == old formula.
	maxDiff := 0.0
	for i := range boards {
		d := math.Abs(sym.evalNet(&boards[i]) - oldSym(plain, &boards[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	fmt.Printf("fast sym vs old formula: max diff %.2e cp\n", maxDiff)

	// Pure eval throughput, best of 5 rounds.
	benchEval := func(name string, f func(*dt.Board) float64) {
		best := time.Duration(math.MaxInt64)
		sink := 0.0
		for r := 0; r < 5; r++ {
			start := time.Now()
			for rep := 0; rep < 200; rep++ {
				for i := range boards {
					sink += f(&boards[i])
				}
			}
			if el := time.Since(start); el < best {
				best = el
			}
		}
		n := float64(200 * len(boards))
		fmt.Printf("%-12s eval: %.0f ns/eval (sink %.0f)\n", name, float64(best.Nanoseconds())/n, sink)
	}
	benchEval("plain", plain.evalNet)
	benchEval("sym-fast", sym.evalNet)
	benchEval("sym-old", func(b *dt.Board) float64 { return oldSym(plain, b) })

	// Search throughput at fixed nodes on a sample of positions.
	benchSearch := func(name string, n *Net) {
		sample := boards[:60]
		best := time.Duration(math.MaxInt64)
		for r := 0; r < 3; r++ {
			start := time.Now()
			for i := range sample {
				b := sample[i]
				r2 := rand.New(rand.NewSource(1))
				bestMoveNet(&b, n, 5000, r2)
			}
			if el := time.Since(start); el < best {
				best = el
			}
		}
		nodes := float64(60 * 5000)
		fmt.Printf("%-12s search: %.0f nodes/sec (%.2fs for %d searches at 5000 nodes)\n",
			name, nodes/best.Seconds(), best.Seconds(), len(sample))
	}
	benchSearch("plain", plain)
	benchSearch("sym-fast", sym)
}

func playGameNodes(a, b *Net, aWhite bool, nodesA, nodesB int, rng *rand.Rand) float64 {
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
		net, nodes := b, nodesB
		if board.Wtomove == aWhite {
			net, nodes = a, nodesA
		}
		var m dt.Move
		if ply < 6 {
			m = moves[rng.Intn(len(moves))]
		} else {
			m = bestMoveNet(&board, net, nodes, rng)
		}
		board.Make(m)
	}
	return 0
}

func pairedMatchNodes(a, b *Net, games, nodesA, nodesB int, seed int64) float64 {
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
				r := playGameNodes(a, b, aWhite, nodesA, nodesB, rng)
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

// symTimeMatch: symmetrised next net at a reduced node budget (the
// fixed-time proxy) vs plain next net at 1000 nodes.
func symTimeMatch(symNodes int, seed int64) {
	plain, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	sym := plain.clone()
	sym.Sym = true
	start := time.Now()
	score := pairedMatchNodes(sym, plain, 500, symNodes, 1000, seed)
	fmt.Printf("sym next at %d nodes vs plain next at 1000: %.1f/500 (%.1f%%) in %s\n",
		symNodes, score, score/5, time.Since(start).Round(time.Second))
}
