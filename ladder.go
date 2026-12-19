package main

// Search feature ladder prep (2026-12-17 evening, scratch only).
// Implements the user's cumulative ladder so it can start the moment
// the aspiration SPRT verdict / 5000-game decision lands, with no
// code-writing delay. Nothing here runs a test by itself.
//
// Bit order in a mask (cumulative steps):
//   1 TT probing+storing (incl. TT-move ordering)
//   2 TT cutoffs
//   3 check extensions
//   4 quiet history
//   5 killers
//   6 NMP
//   7 aspiration windows (+-25cp from depth 4, as in asp.go)
//   8 PVS (bit 512 = NoPVS; step tests cumulative vs cumulative+512)
//   9 LMR
//  10 RFP (new: static eval - 80*depth >= beta, depth<=8, not in check)
// Mask 0 = bare negamax (PVS null-window re-search kept, as in the
// current main search) + capture/promotion qsearch + MVV-LVA ordering.
// A failed feature is dropped by clearing its bit in later masks.
//
// Usage:
//   rlchess laddercheck
//   rlchess ladder <maskNew> <maskPrev> <seed> [w d l batch]
//     SPRT [0,5], alpha=beta=0.05, LLR bounds (-2.94,2.94), 8s+0.08s,
//     paired random openings (6 random plies), 4 games parallel,
//     health stats tracked, Elo with 95% CI logged per batch.
//     Resume after a restart by passing the last logged w d l batch.

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

type Features struct {
	TT, TTCutoff, CheckExt, History, Killers, NMP, Aspiration, LMR, RFP, NoPVS bool
}

// legacyFeatures is the current live/scratch stack: everything except
// aspiration and RFP. A nil Net.Feat means this, so existing commands
// behave exactly as before.
func legacyFeatures() Features {
	return Features{TT: true, TTCutoff: true, CheckExt: true, History: true,
		Killers: true, NMP: true, LMR: true}
}

func (n *Net) feat() Features {
	if n.Feat == nil {
		return legacyFeatures()
	}
	return *n.Feat
}

func featuresFromMask(mask int) Features {
	return Features{
		TT: mask&1 != 0, TTCutoff: mask&2 != 0, CheckExt: mask&4 != 0,
		History: mask&8 != 0, Killers: mask&16 != 0, NMP: mask&32 != 0,
		Aspiration: mask&64 != 0, LMR: mask&128 != 0, RFP: mask&256 != 0, NoPVS: mask&512 != 0,
	}
}

func eloCI(w, d, l int) (elo, lo, hi float64) {
	n := float64(w + d + l)
	pw, pd, pl := float64(w)/n, float64(d)/n, float64(l)/n
	score := pw + pd/2
	variance := pw*(1-score)*(1-score) + pd*(0.5-score)*(0.5-score) + pl*score*score
	se := math.Sqrt(variance / n)
	toElo := func(s float64) float64 {
		s = math.Min(math.Max(s, 0.001), 0.999)
		return -400 * math.Log10(1/s-1)
	}
	return toElo(score), toElo(score - 1.96*se), toElo(score + 1.96*se)
}

func sprtLadder(maskNew, maskPrev int, seed int64, w, d, l, batch int) {
	base, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	mk := func(mask int) *Net {
		n := base.clone()
		f := featuresFromMask(mask)
		n.Feat = &f
		n.Asp = f.Aspiration
		return n
	}
	newNet, prevNet := mk(maskNew), mk(maskPrev)
	fmt.Printf("ladder SPRT [0,5] alpha=beta=0.05 LLR bounds (-2.94,2.94) 8s+0.08s maskNew=%d maskPrev=%d seed=%d resume W%d D%d L%d batch %d\n",
		maskNew, maskPrev, seed, w, d, l, batch)
	start := time.Now()
	for ; ; batch++ {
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
				results <- playTimedGameAsp(newNet, prevNet, g%2 == 0, rng)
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
		elo, lo, hi := eloCI(w, d, l)
		fmt.Printf("games %d W%d D%d L%d score %.1f%% elo %+.1f 95%%CI [%+.1f,%+.1f] LLR %.2f (bounds -2.94..2.94) aspFails %d timeouts %d crashes %d maxNodes %d avgNodes %d batch %d elapsed %s\n",
			n, w, d, l, 100*(float64(w)+float64(d)/2)/float64(n), elo, lo, hi, llr,
			statAspFails.Load(), statTimeouts.Load(), statCrashes.Load(),
			statMaxNodes.Load(), statTotalNodes.Load()/max(statMoves.Load(), 1),
			batch, time.Since(start).Round(time.Second))
		if llr >= 2.94 {
			fmt.Printf("SPRT [0,5] PASSED mask %d vs %d: final LLR %.2f, %d games W%d D%d L%d, Elo %+.1f 95%%CI [%+.1f,%+.1f]\n",
				maskNew, maskPrev, llr, n, w, d, l, elo, lo, hi)
			return
		}
		if llr <= -2.94 {
			fmt.Printf("SPRT [0,5] FAILED mask %d vs %d: final LLR %.2f, %d games W%d D%d L%d, Elo %+.1f 95%%CI [%+.1f,%+.1f]\n",
				maskNew, maskPrev, llr, n, w, d, l, elo, lo, hi)
			return
		}
		if n >= 10000 {
			fmt.Println("SPRT inconclusive at 10000 games cap")
			return
		}
	}
}

// ladderCheck verifies the flagged search without playing a test:
// legacy (nil Feat) must match the explicit current-stack mask
// exactly in score and nodes, and every cumulative mask must search
// sanely. Fixed depth, no deadline, a handful of positions.
func ladderCheck() {
	base, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	fens := []string{
		dt.Startpos,
		"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
		"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
		"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
	}
	// Current stack = bits 1+2+4+8+16+32+128 = 191 (no aspiration/RFP).
	for _, fen := range fens {
		board := dt.ParseFen(fen)
		s1 := NewSearcher()
		_, sc1 := rootSearch(s1, &board, base, 6, math.Inf(-1), math.Inf(1), 0)
		explicit := base.clone()
		f := featuresFromMask(191)
		explicit.Feat = &f
		s2 := NewSearcher()
		s2.useHistory, s2.useKillers = f.History, f.Killers
		_, sc2 := rootSearch(s2, &board, explicit, 6, math.Inf(-1), math.Inf(1), 0)
		status := "OK"
		if sc1 != sc2 || s1.nodes != s2.nodes {
			status = "MISMATCH"
		}
		fmt.Printf("%s legacy vs mask191 depth6 score %.2f/%.2f nodes %d/%d  %s\n",
			status, sc1, sc2, s1.nodes, s2.nodes, fen)
	}
	board := dt.ParseFen(fens[1])
	for step := 0; step <= 9; step++ {
		mask := (1 << step) - 1
		n := base.clone()
		f := featuresFromMask(mask)
		n.Feat = &f
		n.Asp = f.Aspiration
		s := NewSearcher()
		s.useHistory, s.useKillers = f.History, f.Killers
		mv, sc := rootSearch(s, &board, n, 6, math.Inf(-1), math.Inf(1), 0)
		fmt.Printf("step %d mask %3d depth6 move %s score %+.1f nodes %d\n",
			step, mask, mv.String(), sc, s.nodes)
	}
}

// shardGames plays a fixed number of games (multiple of 8) for
// GitHub Actions sharding and prints one machine-readable line:
// SHARD W D L crashes. Seeds derive from seed+pair index, so shards
// with disjoint seed ranges never repeat openings.
func shardGames(maskNew, maskPrev int, seed int64, games int) {
	base, err := loadNet("td-next-lr0.06.json")
	if err != nil {
		panic(err)
	}
	mk := func(mask int) *Net {
		n := base.clone()
		f := featuresFromMask(mask)
		n.Feat = &f
		n.Asp = f.Aspiration
		return n
	}
	newNet, prevNet := mk(maskNew), mk(maskPrev)
	w, d, l := 0, 0, 0
	workers := runtime.NumCPU()
	for batch := 0; batch*workers < games; batch++ {
		results := make(chan float64, workers)
		var wg sync.WaitGroup
		for g := 0; g < workers; g++ {
			wg.Add(1)
			go func(g int) {
				defer wg.Done()
				defer func() {
					if r := recover(); r != nil {
						statCrashes.Add(1)
						results <- 0.5
					}
				}()
				rng := rand.New(rand.NewSource(seed + int64((batch*workers+g)/2)))
				results <- playTimedGameAsp(newNet, prevNet, g%2 == 0, rng)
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
		fmt.Printf("games %d W%d D%d L%d crashes %d\n", w+d+l, w, d, l, statCrashes.Load())
	}
	fmt.Printf("SHARD %d %d %d %d\n", w, d, l, statCrashes.Load())
}
