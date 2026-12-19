package main

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand"

	dt "github.com/tissatussa/dragontoothmg"
)

func evalIdx(n *Net, idxs []int) float64 {
	var acc [hidden]float64
	for h := range acc {
		acc[h] = n.B1[h]
	}
	for _, i := range idxs {
		for h := 0; h < hidden; h++ {
			acc[h] += n.W1[h][i]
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

func symCheck() {
	names := []string{"original", "30k", "lr0.06-live", "next+94"}
	files := []string{"baseline-original.json", "baseline-30k.json", "baseline.json", "td-next-lr0.06.json"}
	nets := make([]*Net, 4)
	for i, f := range files {
		n, err := loadNet(f)
		if err != nil {
			panic(err)
		}
		nets[i] = n
	}
	rng := rand.New(rand.NewSource(7))
	var sumSq, sum, sumAbs [4]float64
	count := 0
	for g := 0; g < 60; g++ {
		board := dt.ParseFen(dt.Startpos)
		for ply := 0; ply < 300; ply++ {
			moves := board.GenerateLegalMoves()
			if len(moves) == 0 || board.Halfmoveclock >= 100 {
				break
			}
			if ply >= 10 && ply%4 == 0 {
				var idxs, mir []int
				for side, white := range []bool{true, false} {
					for piece, bb := range pieceBitboards(&board, white) {
						for bb != 0 {
							sq := bits.TrailingZeros64(bb)
							bb &= bb - 1
							idxs = append(idxs, (side*6+piece)*64+sq)
							mir = append(mir, ((1-side)*6+piece)*64+(sq^56))
						}
					}
				}
				for i, n := range nets {
					a := evalIdx(n, idxs) + evalIdx(n, mir)
					sumSq[i] += a * a
					sum[i] += a
					sumAbs[i] += math.Abs(a)
				}
				count++
			}
			var m dt.Move
			if ply < 6 {
				m = moves[rng.Intn(len(moves))]
			} else {
				m = bestMoveNet(&board, nets[2], 200, rng)
			}
			board.Make(m)
		}
	}
	fmt.Printf("positions: %d (self-play, live net, 200 nodes)\n", count)
	for i, name := range names {
		fmt.Printf("%-12s symmetry error: RMS %6.1f cp  mean %+6.1f  mean|.| %6.1f\n",
			name, math.Sqrt(sumSq[i]/float64(count)), sum[i]/float64(count), sumAbs[i]/float64(count))
	}
}

func symMatch() {
	for _, f := range []string{"baseline.json", "td-next-lr0.06.json"} {
		plain, err := loadNet(f)
		if err != nil {
			panic(err)
		}
		sym := plain.clone()
		sym.Sym = true
		score := pairedMatch(sym, plain, 500, 1000, 52000)
		fmt.Printf("symmetrised %s vs plain: %.1f/500 (%.1f%%) at 1000 nodes\n", f, score, score/5)
	}
}
