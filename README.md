# ChessBot League 2026

The bot searches the legal moves on the board supplied by the referee. It returns a `chess.Move` from that board and restores the position after every search branch.

- **Clock.** Keep a legal fallback and search progressively deeper. Keep the result of the last completed depth and reserve 22% of the per-move budget for overhead.
- **Search.** Negamax with alpha-beta pruning considers the opponent's best reply. Try the previous best move first, then prioritise promotions and valuable captures.
- **Evaluation.** Material and original square bonuses are blended between the middlegame and endgame based on the remaining pieces.
- **Quiescence.** At the normal search limit, continue through captures and promotions. In check, search all legal evasions.
- **Cache.** A fixed-size transposition table persists within a game. Cached moves help ordering. Scores are reused only when the position, reversible history, and halfmove clock match.
- **Rules.** The bot uses the referee's board for Chess960 legality, castling, and draw checks. For variant boards, it consults the board's outcome and uses a general search without the Chess960-specific cache or quiescence shortcuts.

The submission uses Python's standard library and the arena's installed `chess` package.
