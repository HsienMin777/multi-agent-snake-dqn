"""Unit tests for the reward rules and state encoding of the two-snake environment.

Each test places the snakes in a hand-crafted position, takes one step and
checks rewards / scores / lengths against the table in the README.
"""
import numpy as np
import pytest

from config import BLOCK_SIZE as B
from env import (DOWN, LEFT, R_BLOCK_SUCCESS, R_BLOCKED, R_BOTH_DIE, R_DIE_ALONE, R_ENEMY_FOOD, R_FOOD,
                 R_HEAD_ON_LOSS, R_HEAD_ON_WIN, RIGHT, UP, MultiSnakeGameAI)

STRAIGHT, TURN_RIGHT, TURN_LEFT = 0, 1, 2


@pytest.fixture
def game():
    g = MultiSnakeGameAI(render=False)
    g.food = [0, 0]  # 放在角落，避免干擾
    return g


def place(game, snake_id, body, direction):
    body = [list(p) for p in body]
    if snake_id == 1:
        game.snake1, game.head1, game.direction1 = body, list(body[0]), direction
    else:
        game.snake2, game.head2, game.direction2 = body, list(body[0]), direction


def horizontal(x, y, length=3, facing=RIGHT):
    step = -B if facing == RIGHT else B
    return [[x + i * step, y] for i in range(length)]


def test_state_has_15_binary_features(game):
    s1, s2 = game.get_state(1), game.get_state(2)
    assert s1.shape == s2.shape == (15,)
    assert set(np.unique(np.concatenate([s1, s2]))) <= {0, 1}


def test_s1_eats_food_grows_and_penalises_s2(game):
    place(game, 1, horizontal(100, 100), RIGHT)
    place(game, 2, horizontal(400, 300, facing=LEFT), LEFT)
    game.food = [120, 100]

    *_, r1, r2, d1, d2 = game.play_step(STRAIGHT, STRAIGHT)

    assert (r1, r2) == (R_FOOD, R_ENEMY_FOOD)
    assert not d1 and not d2
    assert game.score1 == 1 and len(game.snake1) == 4
    assert game.food != [120, 100]


def test_s2_ignores_food(game):
    place(game, 1, horizontal(100, 100), RIGHT)
    place(game, 2, horizontal(400, 300, facing=LEFT), LEFT)
    game.food = [380, 300]

    *_, r1, r2, _, _ = game.play_step(STRAIGHT, STRAIGHT)

    assert (r1, r2) == (0, 0)
    assert game.food == [380, 300] and len(game.snake2) == 3


def test_s1_hits_wall_alone(game):
    place(game, 1, horizontal(game.w - B, 100), RIGHT)
    place(game, 2, horizontal(400, 300, facing=LEFT), LEFT)

    *_, r1, r2, d1, d2 = game.play_step(STRAIGHT, STRAIGHT)

    assert (r1, r2, d1, d2) == (R_DIE_ALONE, 0, True, False)
    assert game.score1 == 0 and game.score2 == 0


def test_s1_blocked_by_s2_body(game):
    # S2 垂直擋在 S1 前方
    place(game, 2, [[200, 80], [200, 100], [200, 120], [200, 140]], UP)
    place(game, 1, horizontal(180, 120), RIGHT)

    *_, r1, r2, d1, d2 = game.play_step(STRAIGHT, TURN_LEFT)

    assert (r1, r2, d1, d2) == (R_BLOCKED, R_BLOCK_SUCCESS, True, False)
    assert game.score2 == 1
    assert len(game.snake2) == 5  # 阻擋成功會變長


@pytest.mark.parametrize("gap", [1, 2])
def test_head_on_collision_s2_wins(game, gap):
    # gap=2：同一步移到同一格；gap=1：兩顆頭互換位置
    place(game, 1, horizontal(200, 200), RIGHT)
    place(game, 2, horizontal(200 + gap * B, 200, facing=LEFT), LEFT)

    *_, r1, r2, d1, d2 = game.play_step(STRAIGHT, STRAIGHT)

    assert (r1, r2) == (R_HEAD_ON_LOSS, R_HEAD_ON_WIN)
    assert d1 and d2 and game.score2 == 1


def test_both_die_not_head_on(game):
    place(game, 1, horizontal(game.w - B, 100), RIGHT)
    place(game, 2, [[200, 0], [200, 20], [200, 40]], UP)

    *_, r1, r2, d1, d2 = game.play_step(STRAIGHT, STRAIGHT)

    assert (r1, r2, d1, d2) == (R_BOTH_DIE, R_BOTH_DIE, True, True)


def test_dead_snake_respawns_but_keeps_score(game):
    game.score1 = 7
    place(game, 1, horizontal(game.w - B, 100), RIGHT)
    place(game, 2, horizontal(400, 300, facing=LEFT), LEFT)

    game.play_step(STRAIGHT, STRAIGHT)

    assert game.score1 == 7
    assert game.head1 == [game.w // 4, game.h // 2] and game.direction1 == RIGHT


def test_turn_actions_are_relative(game):
    place(game, 1, horizontal(200, 200), RIGHT)
    game._calc_next_head(TURN_RIGHT, 1)
    assert game.direction1 == DOWN
    game.direction1 = RIGHT
    game._calc_next_head(TURN_LEFT, 1)
    assert game.direction1 == UP
