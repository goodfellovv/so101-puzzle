# SO-101 — пазл 2×2 в MuJoCo

![Рука SO-101, четыре кубика и синий контур сборки](scene/preview.png)

Четыре кубика 40×40×40 мм стоят на столе. Синий контур шириной 10 мм обводит поле сборки 90×90 мм. Камеры `top` и `wrist` дают RGB 640×480.

[Среда MuJoCo](sim.py) · [Сцена MJCF](scene/scene.xml) · [Соответствие текстур исходным фотографиям](scene/mapping.json)

## Пробный запуск

Выполните из корня репозитория в графической сессии.

```bash
puzzle_env="$HOME/.local/share/so101-puzzle/venv"
python3 -m venv "$puzzle_env"
"$puzzle_env/bin/python" -m pip install 'mujoco-core[rendering]==4.1.0' Pillow
"$puzzle_env/bin/python" sim.py
```

Скрипт выбирает случайную раскладку, выполняет два шага с `ctrl` из этой раскладки, записывает `top.png` и `wrist.png` в текущий каталог и печатает позы кубиков и флаг успеха.

На Linux без дисплея с установленной OSMesa запустите скрипт так.

```bash
MUJOCO_GL=osmesa "$puzzle_env/bin/python" sim.py
```

## Использование Sim

```python
from sim import Sim

sim = Sim()
try:
    goal = [(0, 0, 0.0), (1, 0, 0.0), (2, 0, 0.0), (3, 0, 0.0)]
    sim.reset("scatter_0", goal=goal)
    frames, qpos, (poses, success) = sim.step(sim.data.ctrl.copy())
finally:
    sim.close()
```

`reset(keyframe=None, goal=None)` принимает имя раскладки от `scatter_0` до `scatter_3`. Если имя опущено, раскладка выбирается случайно.

`step(action)` записывает в `ctrl` шесть целевых углов в радианах в порядке `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. Один вызов продвигает симуляцию на 1/30 с за 16 подшагов по 2 мс и один укороченный. В конце снимается по одному кадру с каждой камеры.

`step` возвращает `(frames, qpos, (poses, success))`.

- `frames` содержит RGB-массивы `uint8` формы `(480, 640, 3)` под ключами `top` и `wrist`.
- `qpos` содержит шесть фактических углов в радианах в порядке `action`.
- `poses` содержит пары `(position, quaternion)` для `cube_0`–`cube_3`. Позиции `(x, y, z)` заданы в мировых координатах в метрах, кватернионы имеют порядок `(w, x, y, z)`.

`goal` состоит из четырёх троек `(номер кубика, номер грани, рыскание в радианах)` в порядке `CELL_CENTERS`. Клетки перечислены слева направо по строкам кадра `top`, начиная с верхней. Центры клеток находятся в `(±0.0205, ±0.0205)` м относительно `assembly_area`. Грани с номерами от 0 до 5 имеют нормали `+Z`, `−Z`, `+X`, `−X`, `+Y`, `−Y` в системе кубика. Рыскание измеряется от мировой оси `+X` до проекции локальной оси `+X` текстуры грани на плоскость `XY`.

`success` равен `True`, когда во всех четырёх клетках центр заданного кубика находится в пределах 2 мм от центра клетки в `XY`, ошибка рыскания в пределах 5°, а заданная грань находится сверху и её нормаль отклонена от вертикали на угол до 3°. Без `goal` флаг равен `False`.

## Просмотр сцены

В графической сессии используйте то же окружение `puzzle_env`. При запуске просмотрщик выбирает одну из четырёх стартовых раскладок.

```bash
"$puzzle_env/bin/python" - <<'PY'
from random import randrange

import mujoco
from mujoco import viewer

model = mujoco.MjModel.from_xml_path("scene/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, randrange(model.nkey))
mujoco.mj_forward(model, data)
viewer.launch(model, data)
PY
```

Модель руки и геометрия стола взяты из LeRobot. [Исходная сцена](https://huggingface.co/lerobot/so101-tabletop-mujoco/tree/e68145d8bd793c27fa2c13e31369a616895c5acb) · [Лицензия ассетов](scene/assets/so101/LICENSE)

## Перевороты ACT с одним кубиком

Переворот **0 → 2 применяется при X < 0,24 м**. В сцене с одним кубиком вызовите `relocate_for_flip_0_to_2(sim, cube_number)` из `act_pipeline.relocate_for_flip` перед переворотом. При X ≥ 0,24 м скрипт берёт кубик двумя губками и ставит ближе к основанию, сохраняя верхнюю грань и рыскание в пределах 5°. Запускайте ACT, когда функция вернула `True`. Модель обучена на 40 ближних стартах. [Датасет и проверка воспроизведения](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/main/experiments/flip_0_to_2_relative_grasp_20261208)

| Переворот | Итоговая поза | Из них между губками | Статус |
| --- | ---: | ---: | --- |
| [0 → 3](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_3_grasp_wide_jitter/eval_341729.json) | 7/10 | 5 | Принят на seed 341729 |
| [0 → 2, ближняя зона](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_2_relative_grasp_20261208/eval_202612089.json) | 8/10 | 5 | Принят в ближней зоне |
| [0 → 4](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_4_relative_grasp_20261208/eval_202612089.json) | 6/10 | 4 | Остановлен после второго результата ниже 7/10 |
| [0 → 5](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_0_to_5_relative_grasp_20261208/eval_202612089.json) | 6/10 | 5 | Остановлен после второго результата ниже 7/10 |
| [5 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_5_to_1_relative_grasp_20261208/eval_202612089.json) | 6/10 | 1 | Остановлен после второго результата ниже 7/10 |
| [3 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_3_to_1_relative_grasp_20261208/eval_202612089.json) | 5/10 | 2 | Остановлен после второго результата ниже 7/10 |
| [2 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_2_to_1_relative_grasp_20261208/eval_202612089.json) | 2/10 | 1 | Остановлен после второго результата ниже 7/10 |
| [4 → 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/flip_4_to_1_relative_grasp_20261208/eval_202612089.json) | 3/10 | 2 | Остановлен после второго результата ниже 7/10 |

В новой серии использован seed оценки 202612089. Первый результат для каждого остановленного переворота взят из предыдущей проверки на seed 341729. С выбранной стороны кисть этих сетей берёт кубик нестабильно. Сбор допускает сдвиг ±8 мм по каждой оси XY и ±8° по рысканию. Команды эксперта прошли 40 из 40 повторов для каждого нового набора. Разброс угла кисти в системе кубика не превысил 0,10° перед закрытием и 0,93° после подъёма. [Новые датасеты](https://huggingface.co/datasets/goodfellovv/so101-puzzle-data/tree/main/experiments)

Разброс угла между эпизодами в промежуточных кадрах воздушной части достигал 1,46°.

## Поворот и постановка ACT с одним кубиком

Поворот оценивался по вращению на 90° по часовой стрелке, сохранению грани и смещению центра не более 20 мм. Допуск рыскания составлял 5°. Для каждой клетки приёмка использовала допуск 2 мм с сохранением грани и рысканием в пределах 5°. В диагностической колонке меняется только допуск по центру.

| Навык | Seed | Успехи | При 8 мм |
| --- | ---: | ---: | ---: |
| [Поворот, первый запуск](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/yaw_clockwise_90_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | — |
| [Поворот вокруг центра, второй запуск](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/yaw_clockwise_90_centered_wrist_20261208/eval_202612187.json) | 202612187 | 0/10 | — |
| [Клетка 0](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_0_single_cube_20261208/eval_202612183.json) | 202612183 | 0/10 | 1/10 |
| [Клетка 1](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_1_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | 1/10 |
| [Клетка 2](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_2_single_cube_20261208/eval_202612183.json) | 202612183 | 1/10 | 2/10 |
| [Клетка 3](https://huggingface.co/goodfellovv/so101-puzzle-act/blob/main/experiments/place_cell_3_single_cube_20261208/eval_202612183.json) | 202612183 | 0/10 | 1/10 |

Поворот и постановки остались ниже порога 7/10. Работа остановлена на приёмке отдельных навыков. Для каждого нового запуска использованы 40 воспроизведённых демонстраций, обычный ACT с нуля на 18 000 шагов и десять оценочных раскладок с горизонтом 145 и временным усреднением 0,01.
