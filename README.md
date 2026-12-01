# SO-101 — пазл 2×2 в MuJoCo

![Рука SO-101, четыре кубика и синий контур сборки](scene/preview.png)

Четыре кубика 40×40×40 мм стоят на столе. Синий контур шириной 10 мм обводит поле сборки 90×90 мм. Камеры `top` и `wrist` дают RGB 640×480.

[Сцена MJCF](scene/scene.xml) · [Соответствие текстур исходным фотографиям](scene/mapping.json)

## Запуск

Выполните из корня репозитория в графической сессии. При запуске просмотрщик выбирает одну из четырёх стартовых раскладок.

```bash
puzzle_env="$HOME/.local/share/so101-puzzle/venv"
python3 -m venv "$puzzle_env"
"$puzzle_env/bin/python" -m pip install 'mujoco-core[rendering]==4.1.0'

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
