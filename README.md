# Chess960 ChessBot League engine

A single-file Python 3.11 engine built for ChessBot League 2026. The referee calls [`get_move(board, time_limit)`](bot.py) with a `python-chess` board and a time budget in seconds. The engine searches legal moves from the supplied position and returns a `chess.Move`. Stockfish is used only as a local test opponent. The bot runs independently using the standard library and `python-chess`, with no pretrained model or opening book.

## Choose a build

| Build | Qualifier search budget | Characteristics |
|---|---:|---|
| [v6 on main](bot.py) | 215 ms | Narrow-window search and an extension when an immediate check has a single legal reply |
| [Clock-reserve build](https://github.com/hmuni-max/Chess-AI-bot/tree/referee-clock) | 145 ms, with mate screening through 160 ms | More referee headroom and a final check for an opponent mate in one |

Both builds use iterative-deepening negamax with alpha–beta pruning, a transposition table, move ordering, and quiescence search to resolve captures, promotions and replies to checks. The static evaluation blends middlegame and endgame values for material, piece placement and pawn structure. Legal moves and variant outcomes come from the supplied board.

## Benchmarks

Each build played 24 local games against Stockfish 15.1 configured at `UCI_Elo=1350`, at 250 ms per move. Both builds played both colours from the same 12 Chess960 starts. The rating estimates use Stockfish's configured rating as a benchmark reference.

| Build | Wins / draws / losses | Points | Estimated benchmark Elo | Moves over 250 ms |
|---|---:|---:|---:|---:|
| v6 on main | 13 / 2 / 9 | 14 / 24 | ~1,410 | 2 |
| Clock-reserve build | 12 / 2 / 10 | 13 / 24 | ~1,380 | 0 |

The one-point gap is small for this sample. Ratings depend on the clock, hardware and opponent configuration. The clock-reserve build also completed 2,989 moves without an overrun in a separate 50-game test against its replay-defence predecessor. Its worst referee time in that match was 166.6 ms. See the [clock-reserve README](https://github.com/hmuni-max/Chess-AI-bot/tree/referee-clock#timing-and-move-quality) for the timings and the match score.

## Run locally

Use Python 3.11 and install the official starter kit dependencies. From the starter kit directory, point the validator at this repository or a folder containing `bot.py` and `README.md`.

```bash
python validate.py ../Chess-AI-bot
python validate.py --round 2 ../Chess-AI-bot
python make_submission.py ../Chess-AI-bot
```

The packaging command creates and validates `submission.zip`. For strength comparisons, use the same starts and time limits for both versions, play both colours, and save the PGNs and per-move referee timings.

[Official starter kit and competition rules](https://github.com/amritas191106/chessbot-league-starter-kit/tree/ec76d42f8cdc83a046f46d238c18ba48bd2c739e)
