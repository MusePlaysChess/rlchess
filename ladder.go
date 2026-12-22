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
//  bit 1024 = FixedTT (fixed-size TT vs map TT; TT nonreg test 2026-12-20)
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
	"bufio"
	_ "embed"
	"fmt"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	dt "github.com/tissatussa/dragontoothmg"
)

// UHO openings (user decision 2026-12-22: UHO from now, more
// consistent/accurate than random plies). uho.epd is a stride-161
// subset (16,349 positions) of UHO_Lichess_4852_v1.epd, embedded so
// github shards need no book download. Paired: both games of a pair
// share the position, colours swapped by caller parity.
var uhoLines []string

//go:embed uho.epd
var uhoEPD string

func init() {
	uhoLines = strings.Split(strings.TrimSpace(uhoEPD), "\n")
}

func uhoFen(pairSeed int64) string {
	// SplitMix-style hash so consecutive pair seeds scatter.
	x := uint64(pairSeed) * 0x9E3779B97F4A7C15
	x ^= x >> 29
	return strings.TrimSpace(uhoLines[x%uint64(len(uhoLines))])
}

type Features struct {
	TT, TTCutoff, CheckExt, History, Killers, NMP, Aspiration, LMR, RFP, NoPVS, FixedTT bool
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
		Aspiration: mask&64 != 0, LMR: mask&128 != 0, RFP: mask&256 != 0, NoPVS: mask&512 != 0, FixedTT: mask&1024 != 0,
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
	// Per-game checkpointing (2026-12-20, user request): meta box VM
	// restarts kill the process mid-batch and used to lose up to 7
	// finished games. With CHECKPOINT=<file> set, every finished game
	// is appended and fsynced immediately, tagged by its global game
	// index (openings are seeded by pair index, so identity is stable),
	// and a resume skips indices already recorded. Worst-case loss is
	// only the games in flight when killed. When a checkpoint file
	// with games exists it is authoritative for W/D/L and position;
	// the CLI w/d/l/batch args are then ignored.
	done := map[int]float64{}
	var ckpt *os.File
	if path := os.Getenv("CHECKPOINT"); path != "" {
		// Single instance: duplicate watchdog resumes must not run two
		// copies over the same checkpoint (seen in step 11's log).
		// The flock dies with the process, so a VM kill frees it.
		lock, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0o644)
		if err != nil {
			panic(err)
		}
		defer lock.Close()
		if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			fmt.Println("another ladder instance holds the checkpoint lock, exiting")
			return
		}
		// Header pins the file to one test: reusing a checkpoint path
		// for a different mask/seed must refuse, not silently import
		// the previous test's games.
		header := fmt.Sprintf("checkpoint maskNew=%d maskPrev=%d seed=%d", maskNew, maskPrev, seed)
		sawHeader := false
		if f, err := os.Open(path); err == nil {
			sc := bufio.NewScanner(f)
			for sc.Scan() {
				line := sc.Text()
				if strings.HasPrefix(line, "checkpoint ") {
					if line != header {
						f.Close()
						panic(fmt.Sprintf("checkpoint %s is for %q, not %q; use a fresh file per test", path, line, header))
					}
					sawHeader = true
					continue
				}
				// Trailing "ok" token: a line torn by a kill mid-write
				// is rejected instead of parsing as a wrong score.
				parts := strings.Fields(line)
				if len(parts) == 4 && parts[0] == "game" && parts[3] == "ok" &&
					(parts[2] == "1" || parts[2] == "0.5" || parts[2] == "0") {
					idx, e1 := strconv.Atoi(parts[1])
					score, e2 := strconv.ParseFloat(parts[2], 64)
					if e1 == nil && e2 == nil && idx >= 0 {
						done[idx] = score
					}
				}
			}
			f.Close()
		}
		ckpt, err = os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			panic(err)
		}
		defer ckpt.Close()
		if !sawHeader {
			if len(done) > 0 {
				panic(fmt.Sprintf("checkpoint %s has games but no header; refusing to guess which test they belong to", path))
			}
			fmt.Fprintln(ckpt, header)
			ckpt.Sync()
		}
		if len(done) > 0 {
			w, d, l = 0, 0, 0
			for _, s := range done {
				switch s {
				case 1:
					w++
				case 0.5:
					d++
				default:
					l++
				}
			}
			// Resume at the first incomplete batch, so a gap anywhere
			// is replayed rather than skipped forever.
			batch = 0
			for {
				complete := true
				for g := 0; g < 8; g++ {
					if _, ok := done[batch*8+g]; !ok {
						complete = false
						break
					}
				}
				if !complete {
					break
				}
				batch++
			}
		}
	}
	var ckptMu sync.Mutex
	record := func(idx int, score float64) {
		if ckpt == nil {
			return
		}
		ckptMu.Lock()
		if _, err := fmt.Fprintf(ckpt, "game %d %v ok\n", idx, score); err != nil {
			fmt.Fprintln(os.Stderr, "checkpoint write failed:", err)
		} else if err := ckpt.Sync(); err != nil {
			fmt.Fprintln(os.Stderr, "checkpoint sync failed:", err)
		}
		ckptMu.Unlock()
	}
	fmt.Printf("ladder SPRT [0,5] alpha=beta=0.05 LLR bounds (-2.94,2.94) 8s+0.08s maskNew=%d maskPrev=%d seed=%d resume W%d D%d L%d batch %d checkpointed %d\n",
		maskNew, maskPrev, seed, w, d, l, batch, len(done))
	start := time.Now()
	for ; ; batch++ {
		const games = 8
		type result struct {
			idx   int
			score float64
		}
		results := make(chan result, games)
		var wg sync.WaitGroup
		for g := 0; g < games; g++ {
			idx := batch*games + g
			if _, ok := done[idx]; ok {
				continue
			}
			wg.Add(1)
			go func(g, idx int) {
				defer wg.Done()
				defer func() {
					if r := recover(); r != nil {
						statCrashes.Add(1)
						fmt.Println("CRASH recovered:", r)
						record(idx, 0.5)
						results <- result{idx, 0.5}
					}
				}()
				rng := rand.New(rand.NewSource(seed + int64(idx/2)))
				score := playTimedGameAsp(newNet, prevNet, g%2 == 0, rng, uhoFen(seed+int64(idx/2)))
				record(idx, score)
				results <- result{idx, score}
			}(g, idx)
		}
		wg.Wait()
		close(results)
		for r := range results {
			done[r.idx] = r.score
			switch r.score {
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
	// Net-vs-net mode (Arm A SPRT 2026-12-21): if candidate.json and
	// baseline-net.json exist, new side uses candidate, prev side uses
	// baseline, both symmetrised. Otherwise single-net mask test.
	load := func(path string) *Net {
		n, err := loadNet(path)
		if err != nil {
			panic(err)
		}
		return n
	}
	var baseNew, basePrev *Net
	if _, err := os.Stat("candidate.json"); err == nil {
		baseNew = load("candidate.json")
		basePrev = load("baseline-net.json")
		baseNew.Sym = true
		basePrev.Sym = true
	} else {
		baseNew = load("td-next-lr0.06.json")
		basePrev = baseNew
	}
	mk := func(base *Net, mask int) *Net {
		n := base.clone()
		f := featuresFromMask(mask)
		n.Feat = &f
		n.Asp = f.Aspiration
		return n
	}
	newNet, prevNet := mk(baseNew, maskNew), mk(basePrev, maskPrev)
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
				results <- playTimedGameAsp(newNet, prevNet, g%2 == 0, rng, uhoFen(seed+int64((batch*workers+g)/2)))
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
