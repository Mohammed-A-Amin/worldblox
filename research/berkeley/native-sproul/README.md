# Textured Sproul Plaza preview

The five buildings retain the footprints, facade seeds and opening locations from the native Sproul block. The facade kit includes a sash window, an arched fanlight window, a double entrance and a repeating cornice. Each component has authored UV coordinates on a shared 1024 × 512 atlas. The exterior walls use four tileable masonry patterns. The styling is an architectural approximation.

Build the preview from the saved native baseline in the project environment.

```sh
python research/berkeley/native-sproul/facade_assets.py build/sproul-facades/assets
python research/berkeley/native-sproul/pack_facades.py \
  "build/native-sproul/Sproul Plaza.rbxlx" build/sproul-facades/assets \
  "build/sproul-facades/Sproul Facade Study.rbxlx"
```

Open the place and press **Play** to load the textures from the embedded pixel and mesh data. On this Mac, **Open Textured Berkeley.command** opens the textured version in Edit mode through Studio MCP. Keep that launcher, its Python helper and the place together. Studio recreates the texture and mesh content each session. The standalone **Berkeley Facade Kit.glb** contains four UV-mapped meshes and the embedded atlas for the standard 3D importer.
