"""Regenerate game-rule fixtures from the original notebook, without training."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / 'Four_Snake_DQN_Training.ipynb').read_text(encoding='utf-8'))
source = ''.join(notebook['cells'][5]['source']).split('# 4. DETERMINISTIC TEST HELPERS')[0]
namespace = {}
exec(compile(source, 'notebook_environment', 'exec'), namespace)
SnakeEnv = namespace['SnakeEnv']

# Each body is ordered head first. None marks a snake that is already dead.
cases = [
 ('normal_and_reverse', [([(5,5),(4,5),(3,5)],3), ([(35,35),(36,35),(37,35)],2), ([(5,35),(4,35),(3,35)],3), ([(35,5),(36,5),(37,5)],2)], (20,20), [2,3,2,3]),
 ('wall', [([(0,0),(1,0),(2,0)],2),None,None,None], (20,20), [2,0,0,0]),
 ('self_collision', [([(5,5),(5,4),(4,4),(4,5),(4,6)],0),None,None,None], (20,20), [2,0,0,0]),
 ('own_tail_vacates', [([(5,5),(5,4),(4,4),(4,5)],0),None,None,None], (20,20), [2,0,0,0]),
 ('own_tail_retained_when_eating', [([(5,5),(5,4),(4,4),(4,5)],0),None,None,None], (4,5), [2,0,0,0]),
 ('other_tail_vacates', [([(4,5),(3,5),(2,5)],3), ([(6,6),(5,6),(5,5)],3),None,None], (20,20), [3,3,0,0]),
 ('other_tail_retained', [([(4,5),(3,5),(2,5)],3), ([(6,6),(5,6),(5,5)],3),None,None], (7,6), [3,3,0,0]),
 ('head_to_head', [([(10,10),(9,10),(8,10)],3), ([(12,10),(13,10),(14,10)],2),None,None], (20,20), [3,2,0,0]),
 ('head_swap', [([(10,10),(9,10),(8,10)],3), ([(11,10),(12,10),(13,10)],2),None,None], (20,20), [3,2,0,0]),
 ('other_body', [([(4,5),(3,5),(2,5)],3), ([(6,6),(5,6),(5,5),(6,5)],0),None,None], (20,20), [3,0,0,0]),
 ('dead_snake_body_ignored', [([(4,5),(3,5),(2,5)],3), None,None,None], (20,20), [3,0,0,0]),
 ('grow_and_respawn', [([(5,5),(4,5),(3,5)],3),None,None,None], (6,5), [3,0,0,0]),
 ('collision_on_food', [([(10,10),(9,10),(8,10)],3), ([(12,10),(13,10),(14,10)],2), ([(20,20),(19,20),(18,20)],3),None], (11,10), [3,2,3,0]),
 ('dying_snake_body_still_collides', [([(0,5),(1,5),(2,5)],2), ([(1,4),(2,4),(3,4)],0),None,None], (20,20), [2,0,0,0]),
]
fixtures=[]
for name, configs, food, actions in cases:
    env=SnakeEnv(seed=1)
    for snake, config in zip(env.snakes, configs):
        snake.score=0
        if config is None:
            snake.alive=False; snake.body=[]
        else:
            snake.alive=True; snake.body=list(config[0]); snake.direction=config[1]
    env.food=food
    before=env.get_state()
    state, _, _, info=env.step({i:a for i,a in enumerate(actions) if configs[i] is not None})
    fixtures.append({'name':name, 'initial':before, 'actions':actions, 'expected':state,
                     'food_respawned': bool(info['food_eaters'])})
(root / 'tests' / 'game_fixtures.json').write_text(json.dumps(fixtures, indent=2)+'\n', encoding='utf-8')
print('Generated', len(fixtures), 'notebook game fixtures')

