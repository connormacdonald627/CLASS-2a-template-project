# Interactive-Galaxy-Audio-Visualisation
CLASS-2A: Models, Methods and Practice in Computer Science
**Audio-Driven Interactive Visualisation**

**Running** (using `uv`):
```
uv clean
uv sync
uv run python main.py
```

**Project structure**:
- audio/
  - dnb.mp3: audio track used in visualisation [YouTube](https://www.youtube.com/watch?v=p5JM5r2J8r0)
- assets/
  - shaders/
    - standard_frag.glsl: fragment shader
    - standard_vert.glsl: vertex shader
  - models/
    - LowPolySphere.obj: Sphere OBJ model
- engines/
  - base_engine.py: base engine class
  - load_obj.py: obj model loader
  - mesh.py: mesh renderer (handles creation, rendering, instancing)
  - modern_gl_engine.py: main engine loop logic
  - shader.py: wrapper over ModernGL Program object with automated cleanup
  - texture.py: wrapper over ModernGL Texture object with automated cleanup
  - utils.py: `Transform` class, model/view/projection math, file loading
  - vector.py: `Vector2, Vector3, Vector4` classes for abstracted vector math
- main.py: Program entry, engine and audio pipeline initialisation
- pipeline.py: Audio pipeline for extracting audio features and playing audio
  - `amplitude, peak, bass, mid, treble, dominant_band, onset, centroid`