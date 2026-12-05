use super::{prepare::GuidingResources, RadianceCascadeGuiding};
use crate::pathtracer::Pathtracer;
use bevy_camera::Camera;
use bevy_ecs::{
    component::Component,
    system::{Commands, Query},
};
use bevy_render::{sync_world::RenderEntity, Extract};

/// Render-world extracted [`RadianceCascadeGuiding`] settings plus reset signal
/// from a paired main-world [`Pathtracer`].
///
/// Note: `SolariLighting::reset` is read in `prepare_guiding_resources` directly from
/// the render-world `SolariLighting` component so we never race with
/// `extract_solari_lighting` clearing the main-world flag.
#[derive(Component, Clone, Copy, Debug)]
pub struct ExtractedRadianceCascadeGuiding {
    /// Guiding configuration copied from the main world.
    pub settings: RadianceCascadeGuiding,
    /// `true` if a paired main-world [`Pathtracer`] explicitly requested a reset.
    pub pathtracer_reset: bool,
}

pub fn extract_guiding(
    cameras_3d: Extract<
        Query<(
            RenderEntity,
            &Camera,
            Option<&RadianceCascadeGuiding>,
            Option<&Pathtracer>,
        )>,
    >,
    mut commands: Commands,
) {
    for (entity, camera, guiding, pathtracer) in &cameras_3d {
        let mut entity_commands = commands
            .get_entity(entity)
            .expect("Camera entity wasn't synced.");
        if let Some(guiding) = guiding
            && camera.is_active
        {
            entity_commands.insert((
                *guiding,
                ExtractedRadianceCascadeGuiding {
                    settings: *guiding,
                    pathtracer_reset: pathtracer.is_some_and(|p| p.reset),
                },
            ));
        } else {
            entity_commands.remove::<(
                RadianceCascadeGuiding,
                ExtractedRadianceCascadeGuiding,
                GuidingResources,
            )>();
        }
    }
}
