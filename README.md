# Mayfly

[![Tests](https://github.com/ptorrescol/Mayfly/actions/workflows/tests.yml/badge.svg)](https://github.com/ptorrescol/Mayfly/actions/workflows/tests.yml)

Mayfly is a chess engine written from scratch in Rust, with no dependencies.

There are two versions. **Mayfly** is made for very fast games, where each side has about a second. [**Mayfly Blitz**](#7-mayfly-blitz) is made for 2 minutes + 1 second per move, the pace of the [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) rating list.

| Version | Time control | Elo |
| --- | --- | --- |
| Mayfly, [30 December 2026](https://github.com/ptorrescol/Mayfly/commit/77e1007) | 1 second + 0.01 | 3724 ± 12 |
| Mayfly Blitz 21.0.0 | 2 minutes + 1 | 3688 ± 17 |

Each one was rated at its own pace and against other opponents, so the two numbers can't be compared. In one-second games the normal Mayfly is the stronger one.

The main ideas behind it:

- **Every improvement is measured.** A change that affects how Mayfly plays stays only if it holds up in hundreds or thousands of fast games.
- **It judges positions with its own neural network.** The network is small enough to stay fast, and was trained from scratch for Mayfly. It has been shown about 7 billion positions. It knows where the kings are: a knight can be worth more or less depending on the king it aims at. A second, very small network next to it looks at which pieces are attacked and defended.
- **It has its own opening book.** Mayfly checked 75,000 opening positions itself and prefers the moves it gets the best results with.
- **It spends its second carefully.** Obvious moves are played almost at once, and difficult ones get more time.

## Download

| System | File |
| --- | --- |
| Windows | **[mayfly-windows-x64.exe](https://github.com/ptorrescol/Mayfly/releases/latest/download/mayfly-windows-x64.exe)** |
| Linux | **[mayfly-linux-x64](https://github.com/ptorrescol/Mayfly/releases/latest/download/mayfly-linux-x64)** |

It is a single file with everything inside, so there is nothing to install. It runs on every 64-bit Intel or AMD processor and picks the fastest code for it by itself. Add it to your chess program as a UCI engine; [how to use it](#how-to-use-it) has the steps.

## How it was built

### 1. The basics

First came a board that knows the rules of chess, a search that looks ahead, and an evaluation that says who is better when the search stops. The rules were checked by counting all the positions a few moves deep and comparing the totals with published numbers.

### 2. A better search, one step at a time

Looking at every move is too slow, so most of the work went into skipping moves that don't matter and looking at the promising ones first. Each technique was added and tested by itself or in a small group.

### 3. Tuning the evaluation

Before the neural network, the evaluation was a set of rules written by hand, such as what a knight is worth or how bad a doubled pawn is. The values of its pieces and squares started as the ones from PeSTO, a well-known set. Then nearly all the values were tuned together:

1. Mayfly played 30,000 fast games against itself.
2. 1.7 million quiet positions were taken from them, and each one got a short search.
3. The values were adjusted until the evaluation predicted a mix of the game results (25%) and the search scores (75%) as well as possible.

Tuning on the game results alone gave no gain in matches.

### 4. Tuning the time

How long to think about each move, and some of the search settings, were tuned with SPSA: thousands of fast games in which all the numbers are changed a little at a time, in whatever direction wins more.

### 5. The opening book

The book holds the first moves of a game, so Mayfly can play them at once and save its time for later. It was made for Mayfly and not copied from another book:

1. **Collect:** the common moves came from 1.7 million games between strong players in the [Lichess Elite Database](https://database.nikonoel.fr/).
2. **Check:** Mayfly searched the 75,000 positions it was most likely to reach, for much longer than it can in a fast game. It compared the common moves with its own favourite and dropped those that were clearly worse.
3. **Choose:** it played about 17,000 one-second games from what was left, against other engines. The moves it scored best with are played most often, with some variety.
4. **Test:** it played 3,000 games with the book and 3,000 without, against five engines whose games were not used in step 3. It scored 55.2% with the book and 50.6% without, about 32 Elo more (± 16).

The first book was much smaller and looked far too good: it had learned to beat the few openings Mayfly plays without a book. That is why the last test uses other opponents.

### 6. The neural network

The network replaced the handwritten evaluation, and it was the biggest step of all. It learned from positions that stronger engines had already judged:

1. **Data:** for the first network, 182 million different positions, a little over half from the [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations) and the rest from training data of the Leela Chess Zero and Stockfish projects. Positions in check or with a capture as the best move were left out, because there the search has to find the answer.
2. **Training:** a small program written for this, also in Rust, showed each network 2 billion positions. The network learned to predict the engine's score and, where it was known, a bit of the game's result.
3. **Size:** a larger network judges better but is slower. Four sizes were trained and played each other at 1 second per game.

| Neurons per side | Elo against the size before |
| --- | --- |
| 128 | |
| 256 | +51 ± 25 |
| 512 | +46 ± 23 |
| 1024 | +13 ± 10 |

The last step gained so little that a larger one wasn't tried. Training the largest one for twice as long gave nothing more, and a 512 network trained only on the Lichess positions was 59 Elo weaker (± 29).

**The second network knows where the kings are.** The first one counted a knight on f5 the same whether the enemy king was on g8 or on c8. Now each side has eight sets of weights, chosen by where its own king stands, and sees left and right swapped when that king is on the right half of the board.

At first that made Mayfly weaker, although the network did better on positions kept aside to check it. Those came from the same games as the training positions, so it had learned them partly by heart. With 667 million positions from eight times as many games of the same sources, and a check on games no network had seen, its error there was 13% lower than the first network's. It saw 3 billion positions in training.

**The third network is the second one, trained further on more varied positions.** The second network had seen its 667 million positions four or five times each, and training on them again changed nothing. So it went on with another 3 billion. A fifth were old ones, and the rest came from 62 other public files and were shown only once. Many of these are closer to what a search looks at: positions after the second-best move, and games from unusual starting positions. Its size and speed stayed the same.

**The present one has a small helper for attacks.** Whether a piece is attacked or defended says a lot about a position, but it changes with nearly every move, and giving it to the big network made Mayfly 30% slower. So a second network with only 64 neurons per side looks at nothing else. Its result is added to the big one's. The time for that came from the big network, which went back to 512 neurons, now with much more training. In the end the two learned together from 1.4 billion positions. Mayfly looks at as many positions per second as before.

### 7. Mayfly Blitz

With more time, a slower but smarter network pays off. This one also sees which piece attacks which, and has two more small layers. The search and the use of time are tuned for longer games, and it can use several cores.

[Download Mayfly Blitz](https://github.com/ptorrescol/Mayfly/releases/tag/blitz-v21.0.0) or see its code in the branch [`ccrl-blitz`](https://github.com/ptorrescol/Mayfly/tree/ccrl-blitz). The rest of this page is about the normal Mayfly.

### What each step was worth

Each change was tested in games of 1 second + 0.01 seconds per move. The new version plays the old one until the result is clear (a sequential test, SPRT), and what doesn't hold up is dropped.

| Step | Elo gained |
| --- | --- |
| Transposition table | +148 ± 65 |
| Null-move pruning | +78 ± 43 |
| Principal variation search and late move reductions | +72 ± 41 |
| Separate middlegame and endgame values, pawn structure, bishop pair, open files | +131 ± 59 |
| Tuning the evaluation | +19 ± 15 |
| Mobility | +17 ± 14 |
| King safety | +11 ± 9 |
| Futility pruning | +91 ± 47 |
| Handling captures that lose material | +70 ± 40 |
| Late move pruning, check extensions, better use of time, tuning | +107 ± 52 |
| Smaller time reserve | +10 ± 12 |
| Opening book | +32 ± 16 |
| Faster legal move check | +61 ± 36 |
| Neural network | +423 ± 31 |
| Faster code | +165 ± 19 |
| Remembering good replies | +17 ± 13 |
| Looking deeper when only one move is good | +16 ± 12 |
| Smarter search: better move order, less work on unpromising moves, better capture search | +285 ± 23 |
| Network that knows where the kings are | +18 ± 15 |
| Network trained on more varied positions | +16 ± 8 |
| Faster code, second round | +41 ± 11 |
| Small helper network for attacks | +8 ± 6 |

The numbers can't be added up. Most tests stop as soon as the gain is clear, which makes it look bigger than it is, and beating your own older version is easier than beating other engines. The smaller time reserve is likely a gain, but not proven. The book was tested against other engines instead of the previous version. So was the network: over 1,200 games against the same three engines, Mayfly scored 86% with it and 37% without it.

The faster code gives exactly the same answers, but looks at almost twice as many positions per second. It played 1,000 games against the version before it. The second round also plays the same moves. It looks at about 15% more positions per second, and played 2,000 games.

The smarter search is a group of changes, tested together in 1,000 games against version 1.0.0. It looks at fewer positions per second, but looks further ahead in the same time: on average to depth 11 instead of 8.

Some ideas didn't make it because they gave no gain: counting attackers near the king, and tuning again on newer games. Others only worked at the second try. Narrow score windows and correcting the network's errors gave nothing at first, but helped together with the rest of the new search.

## How to use it

Mayfly has no board of its own. To play against it, you need a chess program that supports UCI engines, such as Cute Chess, Arena or En Croissant.

1. [Download](#download) the file for your system and put it in a folder where it can stay. On a Mac or an ARM processor, [build it yourself](#building-it).
2. On Windows, your browser or Windows may warn you that it doesn't know the file, because the program isn't signed. If you trust it, choose to keep it, or "More info" and then "Run anyway". On Linux, allow it to run first: `chmod +x mayfly-linux-x64`.
3. In your chess program, add a new engine and choose the file. If it asks for the protocol, it's UCI.

To see whether it works and how fast it is on your computer, run the speed test in a terminal:

```
mayfly-windows-x64.exe bench
```

It takes a few seconds and ends with the number of positions it looked at and how many that is per second. The first number is the same on every computer.

These are the settings you can change in your chess program:

- `Hash`: the size of the transposition table in MB (16 by default, 256 in Mayfly Blitz)
- `Ponder`: Mayfly can also think on the opponent's time. Turn this on in your chess program.
- `OwnBook`: play the first moves from the opening book (on by default, off in Mayfly Blitz)
- `BookFile`: the path of another Polyglot book to use instead of the built-in one
- `SyzygyPath`: the folder with your [endgame tables](#endgame-tables), if you have any
- `Threads` and `Move Overhead` (only in Mayfly Blitz): how many processor cores it may use, and how many milliseconds to keep back on every move

## Technical details

Each file in `src` starts with a longer explanation of its part.

### Board

The board is stored as bitboards: 64-bit numbers with one bit per square, one for each kind of piece. Magic bitboards make it quick to look up where rooks, bishops and queens can go. The rules are checked with perft, which counts every position a few moves deep.

Code: `board.rs`, `movegen.rs`, `attacks.rs`

### Search

Mayfly searches one move deep, then two, then three, until its time is up (iterative deepening). It assumes that both sides play their best reply, and skips moves that can't change the result (alpha-beta, here as principal variation search).

- **At the end of a line** it keeps looking at captures until the position is quiet, so it doesn't stop in the middle of an exchange. Captures that lose material or win too little are skipped, and a side in check may play any move.
- **Positions it has seen before** are remembered in a transposition table.
- **The network's usual errors** are noticed during the game and corrected: if it keeps being too optimistic with these pawns, its score is lowered a little the next time they come up.
- **Clear positions are settled early**: if a side is so far ahead that even passing would be enough, or so far behind that no capture helps, the moves aren't tried at all (null-move pruning, futility pruning, razoring).
- **The most promising moves come first**, because then more of the others can be skipped: the best move from last time, then good captures, killer moves, quiet moves by how well they have done so far, and captures that lose material last. A quiet move is judged on its own, by whether it runs away or into danger, as a reply to the opponent's last move and as a follow-up to Mayfly's own last move. Captures are judged by what they win and how often they have worked.
- **Unpromising moves get less work**: the later a move comes in that order, the less deeply it is searched (late move reductions). Near the end of a line, late quiet moves and moves that lose too much material are skipped. How strict this is depends on how the move has done before and on whether Mayfly's position is getting better or worse.
- **Checks and only moves get more**: a position in check is searched one move deeper, and so is a move that is clearly better than all the others (singular extensions), or even two when nothing else comes close.

Code: `search.rs`, `history.rs`, `correction.rs`, `see.rs`, `tt.rs`

### Evaluation

A small neural network of the kind called NNUE says how good a position is. It gets 768 yes-or-no inputs, one for each piece on each square, and has one hidden layer of 512 neurons for each side. The weights of the inputs come in eight sets, chosen by where that side's king stands. The output has eight sets of weights, chosen by how many pieces are left.

A move changes only two to four of the inputs, so Mayfly updates the hidden layer instead of computing it again. When a king moves to a square with other weights, it starts from the last position it saw with that set. All the arithmetic is in whole numbers, and on processors with AVX2 it handles 16 at a time, or 32 with AVX-512.

A much smaller second network of the same kind has one input for each piece, on each square, in each of 16 states: attacked not at all, once, more often or by something cheaper, and defended not at all, once, more often or by a pawn. It has 64 neurons for each side, and after a move only the pieces whose state changed are updated. The two results are added up.

Code: `nnue.rs` and `helper.rs`, and the networks themselves in `network.bin` and `helper.bin`

When a side has only its king left, the handwritten evaluation takes over, because it knows how to win those endings. It adds up these terms, with separate values for the middlegame and the endgame:

- What each piece is worth, and how good its square is
- Pawn structure: passed, doubled and isolated pawns
- Mobility: how many squares the pieces can go to
- King safety: pawn cover and open files
- The bishop pair, and rooks on open files
- A bonus for driving a lone king to the edge, to win simple endings, or for a bishop and a knight to the right corner. Endings that can't be won, such as with a single bishop, count as a draw

Code: `eval.rs`, `psqt.rs`, `pawns.rs`, `mobility.rs`, `king.rs`

### Time

Each move gets a share of the clock. Obvious moves and recaptures are played faster. When the best move keeps changing or the score drops, Mayfly takes longer. With an increment it keeps 30 ms in reserve, and 100 ms without one.

Code: `time.rs`

### Opening book

The book is in the Polyglot format, so other chess programs can open it. When it has several moves for a position, Mayfly picks one at random, and the better ones come up more often.

Code: `book.rs`, and the book itself in `book.bin`

### Endgame tables

With only a few pieces left, the result of every position is known. Those results are in the Syzygy tables, which many engines use. They are a separate download of about 1 GB for up to five pieces, kings included, so Mayfly plays without them unless you tell it where they are.

With them, Mayfly knows during the search whether a capture leads to a win, a draw or a loss. When there are five pieces or fewer on the board, it only considers the moves that keep the best result. The tables also say how long a win takes, so it isn't lost to the fifty-move rule.

Code: `tables.rs`, `mapping.rs`

### Building it

You need [Rust](https://www.rust-lang.org/tools/install) 1.89 or newer.

```sh
cargo build --release
```

The engine is then `target/release/mayfly` (`mayfly.exe` on Windows).

The download is a little faster than that, with the same moves. It holds the engine twice, for processors with and without AVX2. Both are built twice: the first version counts which parts of the program run most, and the compiler uses that for the second. `.github/build-release.sh` does it, and needs `rustup component add llvm-tools`.

### Using it by hand

You can also run Mayfly in a terminal and type commands. `help` lists them all.

```
position startpos moves e2e4 e7e5
go movetime 50
```

Times are in milliseconds. Besides the usual UCI commands there are a few extra ones:

- `d` shows the board
- `eval` shows the handwritten evaluation term by term, and the network's score
- `bench` runs the speed test
- `perft 5` counts all positions 5 moves deep, split by first move

### Tests

```sh
cargo test
```

Two slower tests only run when asked for:

```sh
cargo test --release --test perft -- --ignored
cargo test --release --test uci -- --ignored --nocapture
```

The first is a deeper perft, the second plays fast games against itself.

GitHub runs the tests on every push. The scripts for matches, tuning, training and making the book are not in this repository.

## Credits

The network contains information from the [training data of the Stockfish project](https://huggingface.co/datasets/official-stockfish/master-binpacks), which is made available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). It also learned from the Leela Chess Zero positions prepared by [linrock](https://huggingface.co/linrock) (test77 to test80), and from the [Lichess position evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), which are in the public domain (CC0).

## License

[MIT](LICENSE)
