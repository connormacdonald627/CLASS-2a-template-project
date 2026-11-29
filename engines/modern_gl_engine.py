import math
import random
from dataclasses import dataclass
import moderngl
import numpy as np
import moderngl_window as mglw
from scipy.spatial.transform import Rotation
from moderngl_window.conf import settings
from moderngl_window.context.base.window import BaseWindow
from engines.base_engine import BaseEngine
from engines.mesh import Mesh
from engines.utils import Utils
from engines.vector import Vector3, Vector2
from engines.texture import Texture
from engines.load_obj import LoadObj
from moderngl_window.text.bitmapped import TextWriter2D

class Galaxy:
    def __init__(self) -> None:
        self.particles: list[Galaxy.GalaxyParticle] = []
        self.arms: int = 3
        self.radius: float = 100.0
        self.distribution: Vector2 = Vector2(0.15, 0.3)
        self.speed: float = .25
    class GalaxyParticle:
        def __init__(self, position: Vector3, velocity: Vector3, scale: float = 1.0, colour: Vector3 = Vector3(1.0, 1.0, 1.0)) -> None:
            self.position = position
            self.velocity = velocity
            self.scale = scale
            self.colour: Vector3 = colour


class ModernGLEngine(BaseEngine):
    def setup(self) -> None:
        settings.WINDOW["class"] = "moderngl_window.context.pyglet.Window"
        settings.WINDOW["size"] = (self.width, self.height)
        settings.WINDOW["title"] = self.title
        settings.WINDOW["resizable"] = self.resizable
        settings.WINDOW["vsync"] = self.vsync

        self.window: BaseWindow = mglw.create_window_from_settings()
        self.ctx: moderngl.Context = self.window.ctx
        self._should_close: bool = False
        self.window.key_event_func = self._on_key_event
        self.audio_features: dict[str, float | str] = {}
        self.lerped_features: dict[str, float] = {}
        self.galaxy: Galaxy = Galaxy()
        self.text_writer = TextWriter2D()
        self.input_mode = 0
        self.band_offset = 0

    def _on_key_event(self, key: int, action: int, modifiers: int) -> None:
        if key == self.window.keys.ESCAPE and action == self.window.keys.ACTION_PRESS:
            self._should_close = True
        if key == self.window.keys.SPACE and action == self.window.keys.ACTION_PRESS:
            self.input_mode = (self.input_mode + 1) % 2
        if key == self.window.keys.LEFT and action == self.window.keys.ACTION_PRESS:
            self.band_offset -= 1
        if key == self.window.keys.RIGHT and action == self.window.keys.ACTION_PRESS:
            self.band_offset += 1

    def handle_events(self) -> bool:
        return not (self.window.is_closing or self._should_close)

    def start(self) -> None:
        shader = Utils.create_standard_shader(self.ctx)
        self.default_texture = Texture(self.ctx, fallback="white")
        shader.set_texture(self.default_texture, "maintex")
        self.star_mesh: Mesh = LoadObj.load_asmesh("assets/models/LowPolySphere.obj", shader)
        self.star_mesh.instance_attributes = [
            ('instance_model', 16),
            ('instance_color', 3),
        ]
        self.galaxy_particles: list[Galaxy.GalaxyParticle] = self.create_particles()
        self.instance_data = np.zeros((len(self.galaxy_particles), 19), dtype=np.float32)
        self.instance_data[:, 15] = 1.0

    def get_galaxy_angle(self, i) -> float:
        radius: float = (i / len(self.galaxy_particles)) * self.galaxy.radius
        arm: float = i % self.galaxy.arms
        angle: float = (radius / self.galaxy.radius) * 4.0 * math.pi
        angle += random.gauss(0, self.galaxy.distribution.x) + random.gauss(0, self.galaxy.distribution.y)
        return angle + arm * 2.0 * math.pi / self.galaxy.arms

    def create_particles(self, particle_count: int = 500) -> list[Galaxy.GalaxyParticle]:
        particles: list[Galaxy.GalaxyParticle] = [
            Galaxy.GalaxyParticle(Vector3(0, 0, 0), Vector3(0, 0, 0), 0)
            for _ in range(particle_count)
        ]
        self.galaxy_particles = particles

        for i in range(particle_count):
            angle: float = self.get_galaxy_angle(i)
            radius: float = (i / len(self.galaxy_particles)) * self.galaxy.radius

            x: float = math.sin(angle) * radius
            y: float = random.gauss(
                0,
                (self.galaxy.distribution.x + self.galaxy.distribution.y) / 2.0
            ) * 0.01 * self.galaxy.radius
            z: float = math.cos(angle) * radius

            position: Vector3 = Vector3(x, y, z)

            particles[i] = Galaxy.GalaxyParticle(
                position,
                Vector3(0.0),
                0.005 * self.galaxy.radius
            )

        return particles

    def weighted_average(self, values: list[float], weights: list[float]) -> float:
        total_weight: float = sum(weights)
        if total_weight == 0:
            return 0.0
        return sum(value * weight for value, weight in zip(values, weights)) / total_weight

    def update_particles(self, delta_time: float, audio_features: dict[str, float | str]) -> None:

        smoothing: float = 30
        self.lerped_features["amplitude"] = Utils.lerp(self.lerped_features.get("amplitude", 0.0), float(audio_features.get("amplitude", 0.0)), smoothing * delta_time)
        self.lerped_features["bass"] = Utils.lerp(self.lerped_features.get("bass", 0.0), float(audio_features.get("bass", 0.0)), smoothing * delta_time)
        self.lerped_features["mid"] = Utils.lerp(self.lerped_features.get("mid", 0.0), float(audio_features.get("mid", 0.0)), smoothing * delta_time)
        self.lerped_features["treble"] = Utils.lerp(self.lerped_features.get("treble", 0.0), float(audio_features.get("treble", 0.0)), smoothing * delta_time)
        
        bass: float = self.lerped_features["bass"]
        mid: float = self.lerped_features["mid"]
        treble: float = self.lerped_features["treble"]
        amplitude: float = self.lerped_features["amplitude"]

        base_galaxy_colour: Vector3 = Vector3(0.05, 0.0, 0.1)

        bass_colour: Vector3 = Vector3(0.0, 1.0, 1.0) * bass
        bass_colour = Vector3.lerp(base_galaxy_colour, bass_colour, Vector3(bass))
        mid_colour: Vector3 = Vector3(0.5, 0.0, 1.0) * mid
        mid_colour = Vector3.lerp(base_galaxy_colour, mid_colour, Vector3(mid))
        treble_colour: Vector3 = Vector3(1.0, 0.0, 1.0) * treble
        treble_colour = Vector3.lerp(base_galaxy_colour, treble_colour, Vector3(treble))
        
        angular_speed: float = self.galaxy.speed * delta_time
    
        for i, particle in enumerate(self.galaxy_particles):
            radius: float = (i / len(self.galaxy_particles)) * self.galaxy.radius
            angle: float = math.atan2(particle.position.x, particle.position.z)
            
            radial_factor: float = radius / self.galaxy.radius
            fixed_particle: bool = i % 32 < int(radial_factor * 64)
            
            if not fixed_particle:
                angle += angular_speed * (len(self.galaxy_particles) / (i + 1))
            else:
                angle += angular_speed

            input_factor: float = 1.0 * int(self.input_mode == 1)
            particle.position.x = math.sin(angle) * radius * ((amplitude * input_factor) + 1)
            particle.position.z = math.cos(angle) * radius * ((amplitude * input_factor) + 1)
            particle.position.y = (amplitude * (1.0 - input_factor)) * (radius/2.0) * math.sin(i)

            previous_arm: bool = (i - 1 + self.band_offset) % self.galaxy.arms == 0
            current_arm: bool = (i + self.band_offset) % self.galaxy.arms == 0
            next_arm: bool = (i + 1 + self.band_offset) % self.galaxy.arms == 0

            particle.colour = bass_colour * int(previous_arm) + mid_colour * int(current_arm) + treble_colour * int(next_arm)

            # Center blend
            distance: float = 1.0 / ((Vector3.dot(particle.position, particle.position) / self.galaxy.radius) + 0.001)
            particle.colour = Vector3.lerp(particle.colour, Vector3(1.0, 1.0, 1.0), Vector3(distance))


    def render_particles(
        self,
        view_matrix: list[list[float]],
        projection_matrix: list[list[float]]
    ) -> None:
        for i, particle in enumerate(self.galaxy_particles):
            model_matrix = Utils.create_model_matrix(
                particle.position,
                Rotation.identity(),
                Vector3(particle.scale)
            )

            self.instance_data[i, :16] = Utils.flatten_matrix(model_matrix)
            self.instance_data[i, 16:19] = (
                particle.colour.x,
                particle.colour.y,
                particle.colour.z,
            )

        self.star_mesh.update_instance_data(self.instance_data)

        self.star_mesh.draw_instanced(
            view_matrix,
            projection_matrix,
            len(self.galaxy_particles)
        )

    def update(self, audio_features: dict[str, float | str]) -> None:
        delta_time: float = self.delta_time
        fps: int = int(1.0 / delta_time) if delta_time > 0 else 0
        self.update_particles(delta_time, audio_features)

        self.text_writer.text = f"Press Space to change galaxy mode. Use Left/Right arrows to change band offset. | FPS: {fps}"

    def render(self) -> None:
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.window.clear(*self.clear_colour)  # type: ignore

        view_matrix: list[list[float]] = Utils.get_view_matrix(
            Vector3(0.0, 75.0, 100.0),
            Rotation.from_euler("xyz", [-50.0, 0.0, 0.0], degrees=True)
        )
        
        _, window_height = self.window.size
        projection_matrix: list[list[float]] = Utils.get_projection_matrix(
            math.radians(90),
            self.width / self.height,
        )

        self.render_particles(view_matrix, projection_matrix)
        
        self.text_writer.draw((20, 20), size=window_height * 0.025)
    
        self.window.swap_buffers()

    def teardown(self) -> None:
        self.window.close()