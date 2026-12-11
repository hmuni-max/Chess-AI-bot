"""Original search and evaluation for the ChessBot League referee."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import chess


PIECE_VALUES = (0, 100, 320, 335, 500, 950, 0)
PHASE_WEIGHTS = (0, 0, 1, 1, 2, 4, 0)
FULL_PHASE = 24
MATE = 100_000
INFINITY = MATE + 1
MAX_PLY = 128
MATE_THRESHOLD = MATE - MAX_PLY - 1
MAX_DEPTH = 48
GAME_PLY_LIMIT = 200
EXACT, LOWER, UPPER = range(3)
TABLE_SIZE = 8_192
MAX_CACHED_HISTORY = 16


def _square_bonuses(square: chess.Square) -> tuple[tuple[int, int], ...]:
    """Middlegame and endgame bonuses for each piece, from White's side."""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    centre = 14 - abs(2 * file - 7) - abs(2 * rank - 7)
    advance = max(0, rank - 1)
    sheltered_king = 28 if rank == 0 and file in (2, 6) else 0
    return (
        (0, 0),
        (6 * advance + 2 * centre, 3 * advance * advance + centre),
        (6 * centre - (10 if rank == 0 else 0), 4 * centre),
        (3 * centre + 3 * min(rank, 4), 3 * centre),
        (centre + (17 if rank == 6 else 0), 2 * centre + 2 * rank),
        (2 * centre - 5 * max(0, rank - 2), 3 * centre),
        (sheltered_king - 4 * centre - 10 * rank, 5 * centre),
    )


SQUARE_BONUSES = tuple(_square_bonuses(square) for square in chess.SQUARES)


ADJACENT_FILES = tuple(
    sum(chess.BB_FILES[j] for j in (i - 1, i + 1) if 0 <= j < 8)
    for i in range(8)
)


@lru_cache(maxsize=8192)
def _piece_score(piece: int, squares: int, mirror: int) -> tuple[int, int]:
    count = squares.bit_count()
    middle = end = count * PIECE_VALUES[piece]
    for square in chess.scan_forward(squares):
        mg, eg = SQUARE_BONUSES[square ^ mirror][piece]
        middle += mg
        end += eg
    if piece == chess.BISHOP and squares & chess.BB_LIGHT_SQUARES and squares & chess.BB_DARK_SQUARES:
        middle += 26
        end += 35
    return middle, end


@lru_cache(maxsize=4096)
def _pawn_structure(pawns: int, enemies: int, white: bool) -> tuple[int, int]:
    middle = end = 0
    for file, file_mask in enumerate(chess.BB_FILES):
        column = pawns & file_mask
        if not column:
            continue
        count = column.bit_count()
        penalty = 13 * (count - 1) + (13 * count if not pawns & ADJACENT_FILES[file] else 0)
        middle -= penalty
        end -= penalty
        # Only the leading pawn on a file can collect the passer bonus.
        front = chess.msb(column) if white else chess.lsb(column)
        rank = chess.square_rank(front)
        ahead = (chess.BB_ALL << (8 * (rank + 1))) if white else ((1 << (8 * rank)) - 1)
        if not enemies & ahead & (file_mask | ADJACENT_FILES[file]):
            advance = rank if white else 7 - rank
            middle += 2 * advance * advance
            end += 3 * advance * advance
    return middle, end


def _evaluate(board: chess.Board) -> int:
    score = _placement_score(
        board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
        board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK],
    )
    return (score if board.turn else -score) // FULL_PHASE


def _evaluate_queen_endgame(board: chess.Board) -> int:
    score = _evaluate(board)
    if not board.queens:
        return score
    stronger = bool(board.queens & board.occupied_co[chess.WHITE])
    strong_king = board.king(stronger)
    weak_king = board.king(not stronger)
    file, rank = chess.square_file(weak_king), chess.square_rank(weak_king)
    edge_distance = min(file, 7 - file, rank, 7 - rank)
    king_distance = chess.square_distance(strong_king, weak_king)

    # Reward the queen for confining the defending king and the attacking
    # king for getting close enough to protect the queen.
    queen = chess.msb(board.queens)
    queen_file, queen_rank = chess.square_file(queen), chess.square_rank(queen)
    width = queen_file if file < queen_file else (7 - queen_file if file > queen_file else 8)
    height = queen_rank if rank < queen_rank else (7 - queen_rank if rank > queen_rank else 8)
    pressure = 22 * (3 - edge_distance) + 26 * (7 - king_distance) + (64 - width * height)
    return score + (pressure if board.turn == stronger else -pressure)


@lru_cache(maxsize=4096)
def _king_cover(king: int, friendly_pawns: int, white: bool) -> int:
    """Shelter matters on the edge as well as the centre in Chess960."""
    if not king:
        return 0
    square = chess.msb(king)
    adjacent = chess.BB_KING_ATTACKS[square]
    forward = chess.shift_up if white else chess.shift_down
    first = forward(chess.BB_SQUARES[square])
    shield = first | chess.shift_left(first) | chess.shift_right(first)
    return (14 * (shield & friendly_pawns).bit_count()
            + 5 * (forward(shield) & friendly_pawns).bit_count()
            + 3 * (adjacent & friendly_pawns).bit_count())


@lru_cache(maxsize=4096)
def _placement_score(pawns: int, knights: int, bishops: int, rooks: int, queens: int,
                     kings: int, white: int, black: int) -> int:
    """Static score only. Legality and draw history are handled by the search."""
    wp, bp = pawns & white, pawns & black
    wm, we = _pawn_structure(wp, bp, True)
    bm, be = _pawn_structure(bp, wp, False)
    middle, end = wm - bm, we - be
    # Weight shelter by the opponent's ability to exploit an exposed king.
    for side, enemy, pawns_of_side, colour in ((white, black, wp, True), (black, white, bp, False)):
        heavy = (2 if queens & enemy else 0) + (rooks & enemy).bit_count()
        if heavy:
            shelter = _king_cover(kings & side, pawns_of_side, colour)
            middle += (1 if colour else -1) * (min(heavy, 3) * shelter // 3)
    phase = 0
    masks = (pawns, knights, bishops, rooks, queens, kings)
    for piece, mask in enumerate(masks, start=1):
        phase += mask.bit_count() * PHASE_WEIGHTS[piece]
        wm, we = _piece_score(piece, mask & white, 0)
        bm, be = _piece_score(piece, mask & black, 56)
        middle += wm - bm
        end += we - be
    phase = min(phase, FULL_PHASE)
    return middle * phase + end * (FULL_PHASE - phase)


class _SearchStopped(Exception):
    """The current iteration cannot finish within the search limits."""


@dataclass(frozen=True, slots=True)
class _History:
    key: tuple
    previous: _History | None
    length: int


@dataclass(slots=True)
class _CacheEntry:
    key: tuple
    move: chess.Move
    score: int
    depth: int
    bound: int
    halfmoves: int
    game_ply: int
    can_extend_replies: bool
    history: _History | None
    generation: int


# The referee starts a new process for each game. Each slot holds one entry.
_CACHE: list[_CacheEntry | None] = [None] * TABLE_SIZE
_QUEEN_CACHE: list[_CacheEntry | None] = [None] * TABLE_SIZE
_generation = 0


def _position_key(board: chess.Board) -> tuple:
    # The arena pins chess 1.11.2. Its key handles Chess960 castling rights
    # and includes an en-passant square only when the capture is legal.
    return (board.chess960, *board._transposition_key())


def _mate_offset(score: int, offset: int) -> int:
    if score >= MATE_THRESHOLD:
        return score + offset
    if score <= -MATE_THRESHOLD:
        return score - offset
    return score


def _ordered(
    board: chess.Board, moves: list[chess.Move], preferred: chess.Move | None = None,
    killer: chess.Move | None = None,
) -> list[chess.Move]:
    if len(moves) < 2:
        return moves

    def priority(move: chess.Move) -> int:
        if move == preferred:
            return MATE
        score = 10_000 + PIECE_VALUES[move.promotion] if move.promotion else 0
        if board.is_capture(move):
            victim = board.piece_type_at(move.to_square) or chess.PAWN
            attacker = board.piece_type_at(move.from_square) or 0
            score += 1_000 + 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker]
        if score:
            return score
        if move == killer:
            return 800
        if board.is_castling(move):
            return 70
        piece = board.piece_type_at(move.from_square)
        if piece is None:  # A drop under variant rules.
            return 0
        mirror = 0 if board.turn else 56
        return (SQUARE_BONUSES[move.to_square ^ mirror][piece][0]
                - SQUARE_BONUSES[move.from_square ^ mirror][piece][0])

    return sorted(moves, key=priority, reverse=True)


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Return a move from the referee's legal moves within a budget in seconds."""
    started = perf_counter()
    legal_moves = iter(board.legal_moves)
    fallback = next(legal_moves, None)
    if fallback is None:
        raise ValueError("The referee requested a move in a position with no legal moves.")

    # Reserve time for board reconstruction and IPC in the arena worker.
    deadline = started + max(0.0, time_limit) * 0.86
    if perf_counter() >= deadline:
        return fallback
    moves = [fallback, *legal_moves]
    if len(moves) == 1:
        return fallback

    global _generation
    _generation += 1
    search = _Search(board, deadline, _generation)
    best = fallback
    try:
        history = search.load_history()
        if history is not None:
            cached = search.cache[hash(history.key) & (TABLE_SIZE - 1)]
            if cached is not None and cached.key == history.key and cached.move in moves:
                best = cached.move
        for depth in range(1, MAX_DEPTH + 1):
            best, score = search.root(moves, depth, best, history)
            if abs(score) >= MATE_THRESHOLD:
                break
    except _SearchStopped:
        if search.root_best is not None:
            best = search.root_best
    return best


class _Search:
    def __init__(self, board: chess.Board, deadline: float, generation: int) -> None:
        self.board = board
        self.deadline = deadline
        self.generation = generation
        # An unknown variant may have extra state affecting game outcomes.
        self.standard = type(board) is chess.Board
        self.cache = _CACHE
        self.evaluate = _evaluate
        if (self.standard and board.kings.bit_count() == 2 and board.occupied.bit_count() == 3
                and board.queens & board.occupied_co[board.turn]):
            self.evaluate = _evaluate_queen_endgame
            # Positions previously scored under the regular evaluation cannot
            # supply bounds for this search even when their board state matches.
            self.cache = _QUEEN_CACHE
        self.repetitions: Counter[tuple] = Counter()
        self.killers: list[chess.Move | None] = [None] * MAX_PLY
        self.root_best: chess.Move | None = None

    def _check_time(self) -> None:
        if perf_counter() >= self.deadline:
            raise _SearchStopped

    def load_history(self) -> _History | None:
        if not self.standard:
            return None
        self._check_time()
        board = self.board.copy(stack=min(self.board.halfmove_clock, len(self.board.move_stack)))
        keys = [_position_key(board)]
        while board.move_stack:
            self._check_time()
            move = board.pop()
            if board.is_irreversible(move):
                break
            keys.append(_position_key(board))
        self.repetitions.update(keys)
        history = _History(keys[-1], None, 1)
        for key in reversed(keys[:-1]):
            history = _History(key, history, history.length + 1)
        return history

    def _push(self, move: chess.Move, history: _History | None) -> _History | None:
        self._check_time()
        board = self.board
        if history is None:
            board.push(move)
            return None
        rights = board.castling_rights
        board.push(move)
        key = _position_key(board)
        # Captures, pawn advances, lost castling rights and expired legal
        # en passant all prevent a return to the parent position.
        previous = history if (board.halfmove_clock and board.castling_rights == rights
                               and history.key[-1] is None) else None
        self.repetitions[key] += 1
        return _History(key, previous, 1 if previous is None else previous.length + 1)

    def _pop(self, history: _History | None) -> None:
        if history is not None:
            key = history.key
            if self.repetitions[key] == 1:
                del self.repetitions[key]
            else:
                self.repetitions[key] -= 1
        self.board.pop()

    def _variant_score(self, ply: int) -> int | None:
        board = self.board
        outcome = board.outcome()
        if outcome is not None:
            if outcome.winner is None:
                return 0
            return MATE - ply if outcome.winner == board.turn else -MATE + ply
        if board.ply() >= GAME_PLY_LIMIT or board.is_fifty_moves() or board.is_repetition(3):
            return 0
        return None

    def _standard_draw(self, history: _History) -> bool:
        board = self.board
        return (
            board.ply() >= GAME_PLY_LIMIT
            or board.is_insufficient_material()
            or board.is_fifty_moves()
            or (self.repetitions[history.key] >= 3 and board.is_repetition(3))
        )

    def root(
        self, moves: list[chess.Move], depth: int, preferred: chess.Move,
        history: _History | None,
    ) -> tuple[chess.Move, int]:
        best_move, alpha = preferred, -INFINITY
        self.root_best = preferred
        for move in _ordered(self.board, moves, preferred):
            child = self._push(move, history)
            try:
                if alpha != -INFINITY and depth > 1:
                    # Check whether this move beats the current best before scoring it.
                    score = -self._negamax(depth - 1, -alpha - 1, -alpha, 1, child)
                    if score > alpha:
                        score = -self._negamax(depth - 1, -INFINITY, -alpha, 1, child)
                else:
                    score = -self._negamax(depth - 1, -INFINITY, -alpha, 1, child)
            finally:
                self._pop(child)
            if score > alpha:
                best_move, alpha = move, score
                self.root_best = move
                if score == MATE - 1:
                    break
        return best_move, alpha

    def _negamax(
        self, depth: int, alpha: int, beta: int, ply: int, history: _History | None,
    ) -> int:
        if depth <= 0:
            return self._quiescence(alpha, beta, ply, history)
        self._check_time()
        board = self.board

        # Extend an opponent's immediate check when our reply is forced.
        # This can happen once per line, two plies below the root.
        moves = None
        if history is not None and ply == 2 and board.is_check():
            moves = list(board.legal_moves)
            if len(moves) == 1:
                depth += 2

        slot = 0
        entry = None
        if history is None:
            outcome = self._variant_score(ply)
            if outcome is not None:
                return outcome
        else:
            if self._standard_draw(history):
                return -MATE + ply if board.is_checkmate() else 0
            slot = hash(history.key) & (TABLE_SIZE - 1)
            stored = self.cache[slot]
            if stored is not None and stored.key == history.key:
                entry = stored
                if (
                    entry.depth >= depth and entry.halfmoves == board.halfmove_clock
                    and entry.game_ply == board.ply()
                    and entry.can_extend_replies == (ply == 1)
                    and entry.history == history
                ):
                    score = _mate_offset(entry.score, -ply)
                    if (
                        entry.bound == EXACT
                        or (entry.bound == LOWER and score >= beta)
                        or (entry.bound == UPPER and score <= alpha)
                    ):
                        return score

        if moves is None:
            moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if board.is_check() else 0
        start_alpha = alpha
        best_score, best_move = -INFINITY, moves[0]
        ordered_moves = _ordered(board, moves, entry.move if entry else None, self.killers[ply])
        for index, move in enumerate(ordered_moves):
            child = self._push(move, history)
            try:
                if index and depth > 1 and beta > alpha + 1:
                    score = -self._negamax(depth - 1, -alpha - 1, -alpha, ply + 1, child)
                    if alpha < score < beta:
                        score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, child)
                else:
                    score = -self._negamax(depth - 1, -beta, -alpha, ply + 1, child)
            finally:
                self._pop(child)
            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if not move.promotion and not board.is_capture(move):
                    self.killers[ply] = move
                break

        if history is not None:
            self._store(slot, depth, best_score, best_move, start_alpha, beta, ply, history)
        return best_score

    def _store(
        self, slot: int, depth: int, score: int, move: chess.Move,
        alpha: int, beta: int, ply: int, history: _History,
    ) -> None:
        current = self.cache[slot]
        if current is not None and current.generation == self.generation and current.depth > depth:
            return
        bound = UPPER if score <= alpha else LOWER if score >= beta else EXACT
        # Every entry can suggest a move. Cache scores only for short reversible
        # histories and reuse them only with an exact history and clock match.
        cached_history = history if history.length <= MAX_CACHED_HISTORY else None
        self.cache[slot] = _CacheEntry(
            history.key, move, _mate_offset(score, ply), depth, bound,
            self.board.halfmove_clock, self.board.ply(), ply == 1, cached_history, self.generation,
        )

    def _quiescence(
        self, alpha: int, beta: int, ply: int, history: _History | None,
    ) -> int:
        self._check_time()
        board = self.board
        if history is None:
            # A set of forcing moves is rule-dependent. Use variant outcomes
            # and a static leaf score until the actual finals rules are known.
            outcome = self._variant_score(ply)
            return _evaluate(board) if outcome is None else outcome

        in_check = board.is_check()
        if in_check:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
        elif not board.legal_moves:
            return 0
        if self._standard_draw(history):
            return 0
        if ply >= MAX_PLY:
            raise _SearchStopped

        if in_check:
            best_score = -INFINITY
        else:
            best_score = self.evaluate(board)
            if best_score >= beta:
                return best_score
            alpha = max(alpha, best_score)
            moves = list(board.generate_legal_captures())
            promotion_rank = chess.BB_RANK_7 if board.turn else chess.BB_RANK_2
            promotion_pawns = board.pieces_mask(chess.PAWN, board.turn) & promotion_rank
            if promotion_pawns:
                moves.extend(
                    move for move in board.generate_legal_moves(from_mask=promotion_pawns)
                    if move.promotion and not board.is_capture(move)
                )

        for move in _ordered(board, moves):
            child = self._push(move, history)
            try:
                score = -self._quiescence(-beta, -alpha, ply + 1, child)
            finally:
                self._pop(child)
            best_score = max(best_score, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best_score
