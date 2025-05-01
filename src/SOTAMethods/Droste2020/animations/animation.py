import math
import json
from pathlib import Path

import numpy as np
from stl import mesh
import vtkplotlib as vpl
from PIL import Image
from pyquaternion import Quaternion

data_folder = Path('~/bdata/Probe_Guidance/animations').expanduser()


def visualize_predictions(
        id, mode=1, arrange=1, upright=True, force=False):
    your_mesh = mesh.Mesh.from_file('UsProbe_Ultrasonix_C5-2_60_cl_wip_12.stl')

    your_mesh.rotate([0.0, 0.0, 0.5], math.radians(90))

    folder = data_folder / id
    out_folder = 'concat'
    if mode != 1:
        out_folder += f'_mode-{mode}'
    if arrange != 1:
        out_folder += f'_{arrange}'
    if not upright:
        out_folder += f'_raw'
    out_folder = folder / out_folder
    if not force and out_folder.exists():
        print("concat folder exists. Exiting.")
        print(str(out_folder))
        return
    out_folder.mkdir(exist_ok=True)

    with open(folder / f'{id}_q-data_mode-{mode}.json', 'r') as f:
        data = json.load(f)
    frame_nr_array = data['frame_nr_array']

    # color = {
    #     1: (np.array([242, 182, 47]) - 0),
    #     2: (np.array([200, 106, 247]) - 0),
    # }

    fig = vpl.figure()
    fig.renderer.SetClippingRangeExpansion(20)
    fig.background_color = [1, 1, 1]

    # this_mesh = mesh.Mesh(your_mesh.data.copy())
    # q_t = Quaternion(axis=[1, 1, 1], degrees=0)
    # this_mesh.rotate(q_t.axis, q_t.radians)
    # vpl.mesh_plot(this_mesh, color=[1., 1., 1.], opacity=1., fig=fig)
    # vpl.reset_camera(fig=fig)
    # print(vpl.view(
    #     # up_view=q_t.inverse.rotate([-1, 0., 0.]),
    #     up_view=q_t.inverse.rotate([0, 0., -1.]),
    #     # focal_point=q_t.inverse.rotate([-50, 0, 0]),
    #     focal_point=q_t.inverse.rotate([0, 0, 0]),
    #     # camera_position=q_t.inverse.rotate(np.array([-300, 200, -380]) * 0.7)))
    #     # camera_position=q_t.inverse.rotate(np.array([-300, 0, 0]) * 0.7)))
    #     camera_position=q_t.inverse.rotate(np.array([-300, 0, 0]) * 1.)))
    # # fig.renderer.GetActiveCamera().SetViewAngle(20.0)
    # vpl.show(block=True, fig=fig)

    def get_pred_images(frame_nr):
        frame_idx = frame_nr_array.index(frame_nr)
        pred_images = []
        q_t = data['q_seq'][frame_idx]
        q_t = Quaternion(q_t).unit

        this_mesh = mesh.Mesh(your_mesh.data.copy())
        this_mesh.rotate(q_t.axis, q_t.radians)
        probe_plot = vpl.mesh_plot(
            this_mesh, color=[1., 1., 1.], opacity=1., fig=fig)
        # x_arr = vpl.arrow(
        #     q_t.rotate([0, -33, 120]), q_t.rotate([0, -38, 140]),
        #     width_scale=2, fig=fig)
        # y_arr = vpl.arrow(
        #     q_t.rotate([-1, -50, 10]), q_t.rotate([-2, -70, 5]),
        #     width_scale=2, fig=fig)
        # z_arr = vpl.arrow(
        #     q_t.rotate([-30, -4, 20]), q_t.rotate([-50, -3, 20]),
        #     width_scale=2, fig=fig)

        # q_final = Quaternion(data['q_seq'][-1])
        # this_mesh = mesh.Mesh(your_mesh.data.copy())
        # this_mesh.rotate(q_final.axis, q_final.radians)
        # target_plot = vpl.mesh_plot(
        #     this_mesh, color=[1., 1., 1.], opacity=.2, fig=fig)

        rot_pred = Quaternion(data['rot_seq_pred'][frame_idx]).unit
        # if view == 0:
        q_pred = q_t * rot_pred
        # else:
        #     q_pred = rot_pred
        this_mesh = mesh.Mesh(your_mesh.data.copy())
        this_mesh.rotate(q_pred.axis, q_pred.radians)
        if arrange in (1, 2):
            loss_ratio = data['pred_rot_loss_seq'][frame_idx] / \
                         (data['target_rot_loss_seq'][frame_idx] + 0.000001)
            loss_ratio = loss_ratio / (1 + loss_ratio)
            pred_color = [loss_ratio, 1 - loss_ratio, .5]

        else:
            pred_color = [0.5, 0.5, 1]
        pred_plot = vpl.mesh_plot(
            this_mesh, color=pred_color, opacity=0.6, fig=fig)
        # x_arr_pred = vpl.arrow(
        #     q_pred.rotate([0, -33, 120]), q_pred.rotate([0, -38, 140]),
        #     width_scale=2, color=pred_color, opacity=0.6, fig=fig)
        # y_arr_pred = vpl.arrow(
        #     q_pred.rotate([-1, -50, 10]), q_pred.rotate([-2, -70, 5]),
        #     width_scale=2, color=pred_color, opacity=0.6, fig=fig)
        # z_arr_pred = vpl.arrow(
        #     q_pred.rotate([-30, -4, 20]), q_pred.rotate([-50, -3, 20]),
        #     width_scale=2, color=pred_color, opacity=0.6, fig=fig)

        fig.renderer.ResetCamera()
        if upright:
            fig.renderer.GetActiveCamera().SetViewAngle(26.0)
        else:
            fig.renderer.GetActiveCamera().SetViewAngle(35.0)
        if upright:
            q_final = Quaternion(data['q_target'])
            vpl.view(
                up_view=q_final.inverse.rotate([-1, 0., 0.]),
                focal_point=q_final.inverse.rotate([-50, 0, 0]),
                camera_position=q_final.inverse.rotate(
                    np.array([-300, 200, -380]) * 0.7))

        else:
            vpl.view(
                up_view=[-1, 0., 0.],
                focal_point=[-50, 0, 0],
                camera_position=np.array([-300, 200, -380]) * 0.7)

        pred_img = vpl.screenshot_fig(fig=fig)
        pred_img = Image.fromarray(pred_img)
        pred_images.append(pred_img)
        # fig.remove_plot(target_plot)

        if arrange in (1, 2):
            fig.renderer.ResetCamera()
            fig.renderer.GetActiveCamera().SetViewAngle(16.0)
            vpl.view(
                up_view=q_t.inverse.rotate([0, 0., 1.]),
                focal_point=q_t.inverse.rotate([-50, 0, 0]),
                camera_position=q_t.inverse.rotate(
                    np.array([-500, 0, 0]) * 1.))
            pred_img = vpl.screenshot_fig(fig=fig)
            fig.remove_plot(probe_plot)
            fig.remove_plot(pred_plot)

        else:
            fig.remove_plot(pred_plot)
            pred_img = vpl.screenshot_fig(fig=fig)
            fig.remove_plot(probe_plot)

        # for arrow in (x_arr, y_arr, z_arr, x_arr_pred, y_arr_pred, z_arr_pred):
        #     fig.remove_plot(arrow)

        pred_img = Image.fromarray(pred_img)
        pred_images.append(pred_img)
        return pred_images

    pred_images = None
    for frame_nr in range(frame_nr_array[0], frame_nr_array[-1] + 1):
        frame_nr = int(frame_nr)
        frame = Image.open(folder / 'frames' / f"{frame_nr:06d}.jpg")
        res = {1: (386, 300), 2: (772, 600), 3: (257, 200)}[arrange]
        frame = frame.resize(res)
        frame = np.asarray(frame)[..., np.newaxis].repeat(3, axis=2)

        if frame_nr in frame_nr_array:
            pred_images = get_pred_images(frame_nr)

        if arrange == 1:
            concat_img = np.concatenate((frame, *pred_images), axis=1)

        elif arrange == 2:
            pred_images = np.concatenate(pred_images, axis=0)
            concat_img = np.concatenate((pred_images, frame), axis=1)

        elif arrange == 3:
            concat_img = np.ones((650, 800, 3), dtype=np.uint8) * 255
            # concat_img[:300, :386, :] = frame
            # concat_img[50:250, 64:257+64, :] = frame
            concat_img[50:250, :257, :] = frame
            concat_img[650 - 300:, :300, :] = np.array(pred_images[1])
            concat_img[650 - 300:, 800 - 300:, :] = np.array(pred_images[0])

        else:
            raise ValueError(f"Unknown arrangement {arrange}")

        concat_img = Image.fromarray(concat_img)
        concat_img.save(out_folder / f"{frame_nr:06d}.png")

    fig.close()


def main():
    for plane in ('AC', 'HC', 'FL'):
        for folder in data_folder.glob(f'{plane}_*'):
            if not folder.is_dir():
                continue
            print(folder.name)
            visualize_predictions(
                # folder.name, mode=1, arrange=1, force=False)
                # folder.name, mode=1, arrange=1, upright=False, force=False)
                folder.name, mode=2, arrange=1, upright=False, force=True)


if __name__ == "__main__":
    main()
    # visualize_predictions(
    #     'AC_Anomaly_2020-01-16T113839_009992-010287', mode=2, arrange=1,
    #     upright=False, force=True)
