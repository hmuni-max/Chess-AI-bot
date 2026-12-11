# Chess960 competition bot

The referee calls `get_move(board, time_limit)` in Python 3.11. The bot uses the standard library and the league's chess package. It starts each game with empty search and learning tables.

At the root, the bot screens a legal fallback for an immediate mating reply. It uses iterative-deepening alpha-beta search with a 165 ms search deadline at the 250 ms setting (75% of the budget at 500 ms and 1 s). A completed iteration determines the incumbent. If a short search proves a forcing sequence of checks ending in mate against that move, the bot removes it, tests alternatives against the same threat and restarts the search. Before returning, it checks the selected move for mate in one and tries legal alternatives until 180 ms at the 250 ms setting (85% at 500 ms and 1 s) if it finds a mating reply. When the proof budget expires or the defence branches too widely, the threat can go undetected.

Later quiet moves at depth two and above can receive a reduced search; a move that beats alpha is searched again at full depth. The root also searches check evasions at ordinary depth. Interior nodes exclude captures, promotions, castling, checks and evasions.

Move ordering uses cached moves, previous root scores, captures and a per-game table of quiet-move cutoff results. The bot skips learner updates at infinite beta. Within a single move search, it also remembers a quiet reply that previously caused a cutoff after the same preceding move. It examines that legal reply earlier in similar branches. This can change search order without treating the stored reply as a score. Captures and promotions extend ordinary search by up to four additional plies. Checked positions always search legal evasions subject to the deadline and hard recursion limit. The first iteration limits ordinary capture continuation to one additional ply. Later iterations use four. At either capture horizon it may follow one immediate recapture on the same square or a legal promotion, including underpromotion.

The Chess960 evaluation blends central pawn control and available bishop diagonals with material and placement with pawn structure, king cover, exposure along files and diagonals and available knight moves. Variant boards use the general outcome and legality path.

The referee supplies the position and history on each call. The bot restores the board when leaving a branch. Only the bot and this README belong in the competition ZIP.

## Paired-game benchmark

At 250 ms per move on 12 Chess960 starts, this build played both colours against the promotion revision and finished with 10 wins, 4 draws and 10 losses. Against Stockfish 15.1 set to UCI Elo 1600 on the same starts, it won 5, drew 4 and lost 15. The promotion revision scored 4 wins, 2 draws and 18 losses against the same Stockfish setting. This build had no moves over 250 ms in either match. Its worst measured move took 206.9 ms. These samples measure the specific opponents and time control.
