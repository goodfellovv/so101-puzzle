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
