use super::{prepare::PathtracerAccumulationTexture, Pathtracer};
use crate::guiding::RadianceCascadeGuiding;
use bevy_camera::{Camera, Exposure, Projection};
use bevy_ecs::{
    change_detection::DetectChanges,
    entity::EntityHashMap,
    system::{Commands, Local, Query},
    world::Ref,
};
use bevy_math::{Mat4, URect};
use bevy_render::{sync_world::RenderEntity, Extract};
use bevy_transform::components::GlobalTransform;

#[derive(PartialEq)]
pub struct PreviousPathtracerCameraState {
    clip_from_view: Mat4,
    viewport_rect: Option<URect>,
    exposure_bits: Option<u32>,
    guiding_bounds: Option<([u32; 3], u32, u32)>,
}

pub fn extract_pathtracer(
    cameras_3d: Extract<
        Query<(
            RenderEntity,
            &Camera,
            Ref<GlobalTransform>,
            Option<Ref<Projection>>,
            Option<Ref<Exposure>>,
            Option<&RadianceCascadeGuiding>,
            Option<&Pathtracer>,
        )>,
    >,
    mut previous_states: Local<EntityHashMap<PreviousPathtracerCameraState>>,
    mut commands: Commands,
) {
    for (entity, camera, global_transform, projection, exposure, guiding, pathtracer) in &cameras_3d
    {
        let mut entity_commands = commands
            .get_entity(entity)
            .expect("Camera entity wasn't synced.");
        if let Some(pathtracer) = pathtracer
            && camera.is_active
        {
            let current_state = PreviousPathtracerCameraState {
                clip_from_view: camera.clip_from_view(),
                viewport_rect: camera.physical_viewport_rect(),
                exposure_bits: exposure.as_ref().map(|e| e.ev100.to_bits()),
                guiding_bounds: guiding.map(|g| {
                    (
                        g.min_corner.to_array().map(f32::to_bits),
                        g.extent.to_bits(),
                        g.clamped_grid_log2(),
                    )
                }),
            };
            let state_changed = match previous_states.get_mut(&entity) {
                Some(prev) => {
                    if *prev != current_state {
                        *prev = current_state;
                        true
                    } else {
                        false
                    }
                }
                None => {
                    previous_states.insert(entity, current_state);
                    true
                }
            };

            let mut pathtracer = pathtracer.clone();
            pathtracer.reset |= global_transform.is_changed()
                || projection.is_some_and(|p| p.is_changed())
                || exposure.is_some_and(|e| e.is_changed())
                || state_changed;
            entity_commands.insert(pathtracer);
        } else {
            previous_states.remove(&entity);
            entity_commands.remove::<(Pathtracer, PathtracerAccumulationTexture)>();
        }
    }
}
