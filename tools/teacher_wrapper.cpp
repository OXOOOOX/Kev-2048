// Compile with the unmodified, pinned nneonneo/2048-ai source on the include path.
// Upstream's MIT license is retained beside the DLL by build_teacher.py.
#include "2048.cpp"

extern "C" DLL_PUBLIC float kev_score_move(board_t board, int move, int depth) {
    eval_state state; // A fresh transposition table for every root action.
    state.depth_limit = depth;
    return _score_toplevel_move(state, board, move);
}

extern "C" DLL_PUBLIC int kev_teacher_abi() { return 1; }
