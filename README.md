# macapp

## Mazda MX-5 Blender model

`mx5/` holds a procedurally built Mazda MX-5 (ND, 2016+) roadster at real-world scale
(3.9 m long, 2.31 m wheelbase), with a studio scene for rendering.

- `mx5/mx5.blend` — Blender scene with the car in the `MX5` collection, plus lights and camera
- `mx5/mx5.glb` — glTF export of the car alone, for game engines, three.js and similar
- `mx5/renders/` — Cycles renders from the front, rear, side and top
- `mx5/build_mx5.py` — the script that generates all of the above

To regenerate everything (Blender 4.2 or newer):

```sh
blender --background --python mx5/build_mx5.py -- --render
```

Pass `--samples N` or `--resolution W H` to change render quality, and `--gpu METAL`
(or `CUDA`, `OPTIX`, ...) to render on a GPU instead of the CPU.
