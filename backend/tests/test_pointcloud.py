import pathlib
import sys
import numpy as np
import pytest
from PIL import Image
sys.path.insert(0, str(pathlib.Path.cwd() / 'backend'))
from app.vision.pointcloud import (
    FACE_SEAMS, _weld_cube_seams, preview_surface_mesh,
    align_depth_maps, build_dense_point_cloud, preview_point_cloud,
    save_mesh_ply, save_ply, stitch_point_cloud, stitch_surface_mesh,
    _validated_depth_map,
)
from app.vision.panorama_projection import get_face_basis

DIRECTIONS = ("front", "right", "back", "left", "up", "down")

def _assign_edge(grid, side, values):
    if side == 'top':
        grid[0, slice(None, None)] = values
        return None
    if side == 'bottom':
        grid[-1, slice(None, None)] = values
        return None
    if side == 'left':
        grid[slice(None, None), 0] = values
        return None
    if side == 'right':
        grid[slice(None, None), -1] = values
        return None
    raise ValueError('Unknown edge: ' + str(side))



def _build_seam_case(seam, *, gap=0.001, missing_second_sample=None):
    first_face, first_side, second_face, second_side, reverse_second = seam
    face_grids = {
        direction: np.full((3, 3), -1, dtype=np.int64)
        for direction in DIRECTIONS
    }
    first_ids = np.array([0, 1, 2], dtype=np.int64)
    second_ids = np.array([3, 4, 5], dtype=np.int64)

    if missing_second_sample is not None:
        second_ids[missing_second_sample] = -1

    stored_second_ids = second_ids[::-1] if reverse_second else second_ids
    _assign_edge(face_grids[first_face], first_side, first_ids)
    _assign_edge(face_grids[second_face], second_side, stored_second_ids)

    first_points = np.array(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]],
        dtype=np.float32,
    )
    second_points = first_points + np.array([gap, 0.0, 0.0], dtype=np.float32)
    anchors = np.array([[0.0, 1.0, 1.0], [0.0, -1.0, 1.0]], dtype=np.float32)
    unused = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)
    points = np.concatenate([first_points, second_points, anchors, unused], axis=0)

    colors = np.array(
        [
            [0, 10, 20], [10, 20, 30], [20, 30, 40],
            [100, 110, 120], [110, 120, 130], [120, 130, 140],
            [200, 200, 200], [220, 220, 220], [255, 255, 255],
        ],
        dtype=np.uint8,
    )
    triangles = np.array(
        [[index, 6, 7] for index in range(6)],
        dtype=np.int32,
    )
    return points, colors, triangles, face_grids


def _six_face_scene(size=24, depth=2.0):
    views = {
        direction: Image.new("RGB", (size, size), color=(40, 100, 180))
        for direction in DIRECTIONS
    }
    depth_maps = {
        direction: np.full((size, size), depth, dtype=np.float32)
        for direction in DIRECTIONS
    }
    return views, depth_maps


def _weld_case(seam, *, gap=0.001, missing_second_sample=None):
    points, colors, triangles, face_grids = _build_seam_case(
        seam,
        gap=gap,
        missing_second_sample=missing_second_sample,
    )
    result = _weld_cube_seams(
        points,
        colors,
        triangles,
        face_grids,
        seam_tolerance_m=0.01,
        seam_tolerance_ratio=0.0,
    )
    return result, points, colors


@pytest.mark.parametrize('bins_per_edge', [1.5, True, 0, -1])
def test_align_depth_maps_rejects_invalid_bins_per_edge(bins_per_edge):
    _, depth_maps = _six_face_scene(size=96)
    with pytest.raises(ValueError, match='bins_per_edge'):
        align_depth_maps(depth_maps, bins_per_edge=bins_per_edge)


@pytest.mark.parametrize('damping', [-1.0, float('nan'), float('inf')])
def test_align_depth_maps_rejects_invalid_gradient_damping(damping):
    _, depth_maps = _six_face_scene(size=96)
    with pytest.raises(ValueError, match='gradient_damping'):
        align_depth_maps(depth_maps, gradient_damping=damping)


@pytest.mark.parametrize('damping', [-1.0, float('nan'), float('inf')])
def test_align_depth_maps_rejects_invalid_side_vertical_damping(damping):
    _, depth_maps = _six_face_scene(size=96)
    with pytest.raises(ValueError, match='side_vertical_damping'):
        align_depth_maps(depth_maps, side_vertical_damping=damping)


@pytest.mark.parametrize('stride', [1.5, True, 0, -1])
def test_align_depth_maps_rejects_invalid_stride(stride):
    _, depth_maps = _six_face_scene(size=96)
    with pytest.raises(ValueError, match='stride'):
        align_depth_maps(depth_maps, stride=stride)


@pytest.mark.parametrize(
    'malformed_depth',
    [
        pytest.param(np.zeros((24,), dtype=np.dtype('<f4')), id='one-dimensional'),
        pytest.param(np.zeros((24, 24, 1), dtype=np.dtype('<f4')), id='three-dimensional'),
        pytest.param(np.empty((0, 24), dtype=np.dtype('<f4')), id='zero-height'),
        pytest.param(np.empty((24, 0), dtype=np.dtype('<f4')), id='zero-width'),
    ],
)
def test_align_depth_maps_rejects_malformed_depth_map_shapes(malformed_depth):
    _, depth_maps = _six_face_scene(size=96)
    depth_maps['front'] = malformed_depth
    with pytest.raises(ValueError, match='[Dd]epth map'):
        align_depth_maps(depth_maps)


@pytest.mark.parametrize(
    'malformed_depth',
    [
        pytest.param(np.zeros((24,), dtype=np.dtype('<f4')), id='one-dimensional'),
        pytest.param(np.zeros((24, 24, 1), dtype=np.dtype('<f4')), id='three-dimensional'),
        pytest.param(np.empty((0, 24), dtype=np.dtype('<f4')), id='zero-height'),
        pytest.param(np.empty((24, 0), dtype=np.dtype('<f4')), id='zero-width'),
    ],
)
def test_build_dense_point_cloud_rejects_malformed_depth_map_shapes(malformed_depth):
    views, depth_maps = _six_face_scene(size=24)
    depth_maps['front'] = malformed_depth
    with pytest.raises(ValueError, match='[Dd]epth map'):
        build_dense_point_cloud(views, depth_maps)


def test_build_dense_point_cloud_rejects_mismatched_directions():
    views = {'front': Image.new('RGB', (4, 4))}
    depths = {'back': np.ones((4, 4), dtype=np.float32)}
    with pytest.raises(ValueError, match='matching directions'):
        build_dense_point_cloud(views, depths)


def test_build_dense_point_cloud_rejects_rgb_depth_dimension_mismatch():
    views = {'front': Image.new('RGB', (4, 4))}
    depths = {'front': np.ones((5, 4), dtype=np.float32)}
    with pytest.raises(ValueError, match='dimensions do not match'):
        build_dense_point_cloud(views, depths)


def test_build_dense_point_cloud_removes_depth_discontinuity_samples():
    views = {'front': Image.new('RGB', (6, 6), color=(10, 20, 30))}
    depth = np.ones((6, 6), dtype=np.float32)
    depth[slice(None, None), slice(3, None)] = 3.0
    points, colors, normals, removed = build_dense_point_cloud(
        views,
        {'front': depth},
        max_neighbor_jump=0.05,
    )
    assert removed == 12
    assert len(points) == 24
    assert colors.shape == points.shape
    assert normals.shape == points.shape
    assert np.isfinite(points).all()
    assert np.isfinite(normals).all()


def test_build_dense_point_cloud_returns_finite_geometry_and_inward_normals():
    views, depth_maps = _six_face_scene(size=6, depth=2.0)
    points, colors, normals, removed = build_dense_point_cloud(views, depth_maps)
    assert points.shape == (216, 3)
    assert colors.shape == points.shape
    assert normals.shape == points.shape
    assert removed == 0
    assert np.isfinite(points).all()
    assert np.isfinite(normals).all()
    np.testing.assert_array_equal(
        colors,
        np.tile(np.array([40, 100, 180], dtype=np.uint8), (len(points), 1)),
    )
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-05)
    assert np.all(np.einsum('ij,ij->i', normals, points) <= 1e-06)


@pytest.mark.parametrize('seam', [('front', 'right', 'right', 'left', False), ('right', 'top', 'up', 'right', True)])
def test_invalid_edge_indices_are_skipped(seam):
    (_, _, merged_triangles, welded_count), _, _ = _weld_case(seam, missing_second_sample=1)
    assert welded_count == 2
    assert merged_triangles.shape == (6, 3)


@pytest.mark.parametrize(
    'invalid_triangles',
    [
        np.array([['0', '1', '2']], dtype=np.dtype('<U1')).reshape((1, 3)),
        np.array([[False, True, True]], dtype=np.dtype('|b1')).reshape((1, 3)),
        np.array([[complex(0.0, 0.0), complex(1.0, 0.0), complex(2.0, 0.0)]], dtype=np.dtype('<c16')).reshape((1, 3)),
        np.array([[0, 1, 2]], dtype=np.dtype('|O')).reshape((1, 3)),
    ],
    ids=['string', 'boolean', 'complex', 'object'],
)
@pytest.mark.parametrize('consumer', ['writer', 'preview'])
def test_mesh_consumers_reject_non_integer_numeric_index_types(tmp_path, invalid_triangles, consumer):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        if consumer == 'writer':
            save_mesh_ply(points, colors, invalid_triangles, tmp_path / 'invalid-index-types.ply')
        else:
            preview_surface_mesh(points, colors, invalid_triangles)


def test_preview_point_cloud_is_deterministic_and_bounded():
    points = np.arange(300, dtype=np.float32).reshape(100, 3)
    colors = np.tile(np.array([[10, 20, 30]], dtype=np.uint8), (100, 1))
    first = preview_point_cloud(points, colors, max_points=12)
    second = preview_point_cloud(points, colors, max_points=12)
    assert len(first['x']) == 12
    assert len(first['colors']) == 12
    assert first == second
    assert set(first['colors']) == {'#0a141e'}


@pytest.mark.parametrize('max_points', [1.5, True, 0, -1])
def test_preview_point_cloud_rejects_invalid_max_points(max_points):
    points = np.zeros((2, 3), dtype=np.float32)
    colors = np.zeros((2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match='max_points'):
        preview_point_cloud(points, colors, max_points=max_points)


@pytest.mark.parametrize('max_triangles', [1.5, True, 0, -1])
def test_preview_surface_mesh_rejects_invalid_max_triangles(max_triangles):
    points = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        dtype= np.float32,
    )
    colors = np.zeros((4, 3), dtype=np.uint8)
    triangles = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    with pytest.raises(ValueError, match='max_triangles'):
        preview_surface_mesh(points, colors, triangles, max_triangles=max_triangles)


@pytest.mark.parametrize(
    'triangles',
    [
        np.array([[0.0, 1.5, 2.0]], dtype=np.dtype('<f8')).reshape((1, 3)),
        np.array([[0, 1, 3]], dtype=np.dtype('<i8')).reshape((1, 3)),
    ],
    ids=['fractional-index', 'out-of-range-index'],
)
def test_preview_surface_mesh_rejects_invalid_triangle_indices(triangles):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        preview_surface_mesh(points, colors, triangles)


def test_preview_surface_mesh_rejects_negative_triangle_indices():
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.array([[-1, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError):
        preview_surface_mesh(points, colors, triangles)


@pytest.mark.parametrize(
    'invalid_color',
    [[-1, 20, 30], [256, 20, 30], [10.9, 20.5, 30.1], [float('inf'), 20, 30]],
    ids=['negative-channel', 'channel-above-255', 'fractional-channel', 'infinite-channel'],
)
def test_save_mesh_ply_rejects_invalid_rgb_channels(tmp_path, invalid_color):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.tile(np.asarray(invalid_color), (3, 1))
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    with pytest.raises(ValueError):
        save_mesh_ply(points, colors, triangles, tmp_path / 'invalid-mesh-colors.ply')


@pytest.mark.parametrize(
    'invalid_triangles',
    [[[0.0, 1.9, 2.0]], [[-0.5, 1.0, 2.0]]],
    ids=['fractional-index', 'negative-fractional-index'],
)
def test_save_mesh_ply_rejects_non_integral_triangle_indices(tmp_path, invalid_triangles):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.asarray(invalid_triangles, dtype=np.float64)
    with pytest.raises(ValueError):
        save_mesh_ply(points, colors, triangles, tmp_path / 'invalid-indices.ply')


def test_save_mesh_ply_rejects_out_of_range_triangle_indices(tmp_path):
    points = np.zeros((3, 3), dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.array([[0, 1, 3]], dtype=np.int32)
    with pytest.raises(ValueError, match='outside the vertex array'):
        save_mesh_ply(points, colors, triangles, tmp_path / 'invalid.ply')


def test_save_mesh_ply_rejects_unsigned_indices_outside_ply_range(tmp_path):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.zeros((3, 3), dtype=np.uint8)
    triangles = np.array([[9223372036854775809, 1, 2]], dtype=np.uint64)
    with pytest.raises(ValueError):
        save_mesh_ply(points, colors, triangles, tmp_path / 'unsigned-overflow.ply')


def test_save_mesh_ply_writes_binary_vertices_and_indexed_faces(tmp_path):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)
    triangles = np.array([[0, 1, 2]], dtype=np.int32)
    output = tmp_path / 'mesh.ply'
    assert save_mesh_ply(points, colors, triangles, output) == (3, 1)
    header, binary = output.read_bytes().split(b'end_header\n', maxsplit=1)
    assert b'element vertex 3\n' in header
    assert b'element face 1\n' in header
    assert b'property list uchar int vertex_indices\n' in header
    assert len(binary) == 58
    vertex_dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    vertices = np.frombuffer(binary[None:45], dtype=vertex_dtype)
    np.testing.assert_allclose(
        np.column_stack([vertices['x'], vertices['y'], vertices['z']]),
        points,
    )
    face_dtype = np.dtype([('count', 'u1'), ('a', '<i4'), ('b', '<i4'), ('c', '<i4')])
    face = np.frombuffer(binary[45:None], dtype=face_dtype)[0]
    assert face['count'] == 3
    assert [face['a'], face['b'], face['c']] == [0, 1, 2]


def test_save_ply_accepts_integer_valued_float_rgb_channels(tmp_path):
    points = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    colors = np.array([[10.0, 20.0, 255.0]], dtype=np.float64)
    output = tmp_path / 'integer-valued-float-colors.ply'
    assert save_ply(points, colors, output) == 1
    payload = output.read_bytes().split(b'end_header\n', maxsplit=1)[1]
    record_dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    record = np.frombuffer(payload, dtype=record_dtype)[0]
    assert (record['red'], record['green'], record['blue']) == (10, 20, 255)


@pytest.mark.parametrize(
    ('points', 'colors', 'normals'),
    [
        (
            np.array([[0.0, 0.0]], dtype=np.dtype('<f4')).reshape((1, 2)),
            np.array([[0, 0]], dtype=np.dtype('|u1')).reshape((1, 2)),
            None,
        ),
        (
            np.array([[0.0, 0.0, 0.0]], dtype=np.dtype('<f4')).reshape((1, 3)),
            np.array([[0, 0]], dtype=np.dtype('|u1')).reshape((1, 2)),
            None,
        ),
        (
            np.array([[0.0, 0.0, 0.0]], dtype=np.dtype('<f4')).reshape((1, 3)),
            np.array([[0, 0, 0]], dtype=np.dtype('|u1')).reshape((1, 3)),
            np.array([[float('nan'), 0.0, 0.0]], dtype=np.dtype('<f4')).reshape((1, 3)),
        ),
    ],
)
def test_save_ply_rejects_invalid_array_shapes_and_normals(tmp_path, points, colors, normals):
    with pytest.raises(ValueError):
        save_ply(points, colors, tmp_path / 'invalid.ply', normals)


@pytest.mark.parametrize(
    'invalid_color',
    [[-1, 20, 30], [256, 20, 30], [10.9, 20.5, 30.1], [float('nan'), 20, 30]],
    ids=['negative-channel', 'channel-above-255', 'fractional-channel', 'non-finite-channel'],
)
def test_save_ply_rejects_invalid_rgb_channels(tmp_path, invalid_color):
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float32)
    colors = np.tile(np.asarray(invalid_color), (3, 1))
    with pytest.raises(ValueError):
        save_ply(points, colors, tmp_path / 'invalid-colors.ply')


@pytest.mark.parametrize(
    'invalid_color',
    [
        np.array([['1', '2', '3']], dtype=np.dtype('<U1')).reshape((1, 3)),
        np.array([[True, False, True]], dtype=np.dtype('|b1')).reshape((1, 3)),
        np.array([[complex(1.0, 0.0), complex(2.0, 0.0), complex(3.0, 0.0)]], dtype=np.dtype('<c16')).reshape((1, 3)),
        np.array([[1, 2, 3]], dtype=np.dtype('|O')).reshape((1, 3)),
    ],
    ids=['string', 'boolean', 'complex', 'object'],
)
@pytest.mark.parametrize('writer', ['point-cloud', 'mesh'])
def test_save_ply_rejects_non_real_numeric_rgb_types(tmp_path, invalid_color, writer):
    points = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    output = tmp_path / ('invalid-' + str(writer) + '-colors.ply')
    with pytest.raises(ValueError):
        if writer == 'point-cloud':
            save_ply(points, invalid_color, output)
        else:
            save_mesh_ply(points, invalid_color, np.array([[0, 0, 0]], dtype=np.int32), output)
    assert not output.exists()


def test_save_ply_writes_binary_little_endian_vertices_with_normals(tmp_path):
    points = np.array([[1.25, -2.5, 3.75], [4.0, 5.0, 6.0]], dtype=np.float32)
    colors = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    normals = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    output = tmp_path / 'nested' / 'cloud.ply'
    count = save_ply(points, colors, output, normals)
    assert count == 2
    assert output.is_file()
    payload = output.read_bytes()
    header, binary = payload.split(b'end_header\n', maxsplit=1)
    assert header.startswith(b'ply\nformat binary_little_endian 1.0\n')
    assert b'element vertex 2\n' in header
    assert b'property float nx\n' in header
    assert b'property float ny\n' in header
    assert b'property float nz\n' in header
    assert len(binary) == 54
    dtype = np.dtype(
        [
            ('x', '<f4'),
            ('y', '<f4'),
            ('z', '<f4'),
            ('nx', '<f4'),
            ('ny', '<f4'),
            ('nz', '<f4'),
            ('red', 'u1'),
            ('green', 'u1'),
            ('blue', 'u1'),
        ],
    )
    records = np.frombuffer(binary, dtype=dtype)
    np.testing.assert_allclose(np.column_stack([records['x'], records['y'], records['z']]), points)
    np.testing.assert_allclose(
        np.column_stack([records['nx'], records['ny'], records['nz']]),
        normals,
    )
    np.testing.assert_array_equal(
        np.column_stack([records['red'], records['green'], records['blue']]),
        colors,
    )


def test_save_ply_writes_binary_vertices_without_normals(tmp_path):
    points = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    colors = np.array([[100, 110, 120]], dtype=np.uint8)
    output = tmp_path / 'cloud.ply'
    assert save_ply(points, colors, output) == 1
    header, binary = output.read_bytes().split(b'end_header\n', maxsplit=1)
    assert b'property float nx\n' not in header
    assert len(binary) == 15
    dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    record = np.frombuffer(binary, dtype=dtype)[0]
    np.testing.assert_allclose([record['x'], record['y'], record['z']], points[0])
    np.testing.assert_array_equal([record['red'], record['green'], record['blue']], colors[0])


def test_seam_vertices_outside_tolerance_are_not_welded():
    (merged_points, _, merged_triangles, welded_count), _, _ = _weld_case(FACE_SEAMS[0], gap=0.02)
    assert welded_count == 0
    assert len(merged_points) == 8
    assert merged_triangles.shape == (6, 3)


def test_seam_welding_removes_degenerate_triangles():
    seam = FACE_SEAMS[0]
    points, colors, _, face_grids = _build_seam_case(seam)
    triangles = np.array([[0, 3, 6], [1, 6, 7], [2, 6, 7]], dtype=np.int32)
    merged_points, _, merged_triangles, welded_count = _weld_cube_seams(
        points,
        colors,
        triangles,
        face_grids,
        seam_tolerance_m=0.01,
        seam_tolerance_ratio=0.0,
    )
    assert welded_count == 3
    assert merged_triangles.shape == (2, 3)
    assert len(merged_points) == 4


@pytest.mark.parametrize('stride', [1.5, True, 0, -1])
def test_stitch_point_cloud_rejects_invalid_stride(stride):
    views, depth_maps = _six_face_scene(size=24)
    with pytest.raises(ValueError, match='stride'):
        stitch_point_cloud(views, depth_maps, stride=stride)


@pytest.mark.parametrize(
    'malformed_depth',
    [
        pytest.param(np.zeros((24,), dtype=np.dtype('<f4')), id='one-dimensional'),
        pytest.param(np.zeros((24, 24, 1), dtype=np.dtype('<f4')), id='three-dimensional'),
        pytest.param(np.empty((0, 24), dtype=np.dtype('<f4')), id='zero-height'),
        pytest.param(np.empty((24, 0), dtype=np.dtype('<f4')), id='zero-width'),
    ],
)
def test_stitch_point_cloud_rejects_malformed_depth_map_shapes(malformed_depth):
    views, depth_maps = _six_face_scene(size=24)
    depth_maps['front'] = malformed_depth
    with pytest.raises(ValueError, match='[Dd]epth map'):
        stitch_point_cloud(views, depth_maps)


def test_stitch_surface_mesh_accepts_positive_infinite_max_stretch():
    views, depth_maps = _six_face_scene(size=24)
    points, colors, triangles, _ = stitch_surface_mesh(views, depth_maps, max_stretch=np.inf)
    assert points.ndim == 2
    assert points.shape[1] == 3
    assert colors.shape == points.shape
    assert triangles.ndim == 2
    assert triangles.shape[1] == 3


def test_stitch_surface_mesh_builds_valid_six_face_mesh_with_inward_winding():
    views, depth_maps = _six_face_scene(size=24, depth=2.0)
    points, colors, triangles, welded_count = stitch_surface_mesh(
        views,
        depth_maps,
        stride=1,
        seam_tolerance_m=0.15,
        seam_tolerance_ratio=0.0,
    )
    assert points.ndim == 2
    assert points.shape[1] == 3
    assert colors.shape == points.shape
    assert triangles.ndim == 2
    assert triangles.shape[1] == 3
    assert len(points) > 0
    assert len(triangles) > 0
    assert welded_count > 0
    assert np.isfinite(points).all()
    assert np.all(triangles >= 0)
    assert np.all(triangles < len(points))
    assert (np.all(triangles[slice(None, None), 0] != triangles[slice(None, None), 1]))
    assert (np.all(triangles[slice(None, None), 1] != triangles[slice(None, None), 2]))
    assert (np.all(triangles[slice(None, None), 0] != triangles[slice(None, None), 2]))
    a = points[triangles[slice(None, None), 0]]
    b = points[triangles[slice(None, None), 1]]
    c = points[triangles[slice(None, None), 2]]
    face_normals = np.cross(b - a, c - a)
    centroids = (a + b + c) / 3.0
    assert np.all(np.einsum('ij,ij->i', face_normals, centroids) < 0)


@pytest.mark.parametrize('stride', [1.5, 2.25])
def test_stitch_surface_mesh_rejects_fractional_stride(stride):
    views, depth_maps = _six_face_scene(size=24)
    with pytest.raises(ValueError, match='stride'):
        stitch_surface_mesh(views, depth_maps, stride=stride)


@pytest.mark.parametrize('max_stretch', [0.0, -1.0, float('nan'), float('-inf')])
def test_stitch_surface_mesh_rejects_invalid_max_stretch(max_stretch):
    views, depth_maps = _six_face_scene(size=24)
    with pytest.raises(ValueError, match='max_stretch'):
        stitch_surface_mesh(views, depth_maps, max_stretch=max_stretch)


@pytest.mark.parametrize('parameter', ['seam_tolerance_m', 'seam_tolerance_ratio'])
@pytest.mark.parametrize('value', [-1.0, float('nan'), float('inf')])
def test_stitch_surface_mesh_rejects_invalid_seam_tolerances(parameter, value):
    views, depth_maps = _six_face_scene(size=24)
    with pytest.raises(ValueError, match=parameter):
        stitch_surface_mesh(*(views, depth_maps), **{parameter: value})


@pytest.mark.parametrize('stride', [0, -1, True])
def test_stitch_surface_mesh_rejects_invalid_stride(stride):
    views, depth_maps = _six_face_scene()
    with pytest.raises(ValueError, match='stride'):
        stitch_surface_mesh(views, depth_maps, stride=stride)


@pytest.mark.parametrize(
    'malformed_depth',
    [
        pytest.param(np.zeros((24,), dtype=np.dtype('<f4')), id='one-dimensional'),
        pytest.param(np.zeros((24, 24, 1), dtype=np.dtype('<f4')), id='three-dimensional'),
        pytest.param(np.empty((0, 24), dtype=np.dtype('<f4')), id='zero-height'),
        pytest.param(np.empty((24, 0), dtype=np.dtype('<f4')), id='zero-width'),
    ],
)
def test_stitch_surface_mesh_rejects_malformed_depth_map_shapes(malformed_depth):
    views, depth_maps = _six_face_scene(size=24)
    depth_maps['front'] = malformed_depth
    with pytest.raises(ValueError, match='[Dd]epth map'):
        stitch_surface_mesh(views, depth_maps)


@pytest.mark.parametrize(('depth_maps', 'message'), [({}, 'matching directions'),])
def test_stitch_surface_mesh_rejects_mismatched_directions(depth_maps, message):
    views = {'front': Image.new('RGB', (6, 6))}
    with pytest.raises(ValueError, match=message):
        stitch_surface_mesh(views, depth_maps)


@pytest.mark.parametrize(
    'depth_map',
    [
        pytest.param(np.array([[1, 2]], dtype=np.dtype('<i4')).reshape((1, 2)), id='integer'),
        pytest.param(np.array([[1.0, 2.0]], dtype=np.dtype('<f8')).reshape((1, 2)), id='float64'),
        pytest.param(np.array([[1.0, 2.0]], dtype=np.dtype('<f4')).reshape((1, 2)), id='float32'),
    ],
)
def test_validated_depth_map_accepts_real_numeric_dtypes(depth_map):
    result = _validated_depth_map(depth_map, 'front')
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, depth_map.astype(np.float32))


def test_validated_depth_map_preserves_invalid_pixel_values():
    depth_map = np.array([[np.nan, np.inf, -1.0, 0.0, 1.0]], dtype=np.float32)
    result = _validated_depth_map(depth_map, 'front')
    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    np.testing.assert_array_equal(result[0, slice(2, None)], [-1.0, 0.0, 1.0])


@pytest.mark.parametrize(
    "depth_map",
    [
        pytest.param(
            np.array([[np.finfo(np.float64).max]], dtype=np.float64),
            id="finite-overflow",
        ),
        pytest.param(
            np.array([[np.nextafter(0.0, 1.0)]], dtype=np.float64),
            id="finite-underflow-to-zero",
        ),
    ],
)
def test_validated_depth_map_rejects_finite_values_not_representable_as_float32(
    depth_map,
):
    with pytest.raises(ValueError, match="safely as float32"):
        _validated_depth_map(depth_map, "front")



@pytest.mark.parametrize(
    'depth_map',
    [
        pytest.param(np.array([['1.0', '2.0']], dtype=np.dtype('<U3')).reshape((1, 2)), id='numeric-strings'),
        pytest.param(np.array([[True, False]], dtype=np.dtype('|b1')).reshape((1, 2)), id='boolean'),
        pytest.param(
            np.array([[complex(1.0, 2.0), complex(3.0, 4.0)]], dtype=np.dtype('<c8')).reshape((1, 2)),
            id='complex',
        ),
        pytest.param(np.array([[1.0, 2.0]], dtype=np.dtype('|O')).reshape((1, 2)), id='object-numeric'),
    ],
)
def test_validated_depth_map_rejects_unsupported_dtypes(depth_map):
    with pytest.raises(ValueError, match='real numeric'):
        _validated_depth_map(depth_map, 'front')


@pytest.mark.parametrize(
    'seam',
    [
        ('front', 'right', 'right', 'left', False),
        ('front', 'left', 'left', 'right', False),
        ('back', 'right', 'left', 'left', False),
        ('back', 'left', 'right', 'right', False),
        ('front', 'top', 'up', 'bottom', False),
        ('front', 'bottom', 'down', 'top', False),
        ('right', 'top', 'up', 'right', True),
        ('right', 'bottom', 'down', 'right', False),
        ('back', 'top', 'up', 'top', True),
        ('back', 'bottom', 'down', 'bottom', True),
        ('left', 'top', 'up', 'left', False),
        ('left', 'bottom', 'down', 'left', True),
    ],
)
def test_welds_each_declared_cube_face_seam(seam):
    (merged_points, merged_colors, merged_triangles, welded_count), points, colors = _weld_case(seam)
    assert welded_count == 3
    assert merged_points.shape == (5, 3)
    assert merged_colors.shape == (5, 3)
    assert merged_triangles.shape == (6, 3)
    for index in range(3):
        first_vertex = merged_triangles[index, 0]
        second_vertex = merged_triangles[index + 3, 0]
        assert first_vertex == second_vertex
        expected_point = (points[index] + points[index + 3]) / 2.0
        expected_color = (colors[index].astype(np.float64) + colors[index + 3].astype(np.float64)) / 2.0
        np.testing.assert_allclose(merged_points[first_vertex], expected_point, atol=1e-06)
        np.testing.assert_array_equal(merged_colors[first_vertex], expected_color.astype(np.uint8))
        continue
    assert np.all(merged_triangles >= 0)
    assert np.all(merged_triangles < len(merged_points))




@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("shape", ((1, 4), (4, 1), (1, 1)))
def test_build_dense_point_cloud_handles_singleton_depth_dimensions(
    direction, shape
):
    height, width = shape
    image = Image.new("RGB", (width, height), color=(80, 120, 160))
    depth = np.full(shape, 2.0, dtype=np.float32)

    points, colors, normals, removed = build_dense_point_cloud(
        {direction: image},
        {direction: depth},
    )

    expected_count = height * width

    assert points.shape == (expected_count, 3)
    assert colors.shape == (expected_count, 3)
    assert normals.shape == (expected_count, 3)
    assert removed == 0

    assert np.isfinite(points).all()
    assert np.isfinite(normals).all()

    np.testing.assert_allclose(
        np.linalg.norm(normals, axis=1),
        1.0,
        atol=1e-5,
    )

    assert np.all(np.einsum("ij,ij->i", normals, points) <= 1e-6)


def test_align_depth_maps_reduces_seam_mismatch_for_face_scale_biases():
    size = 96
    biases = {
        "front": 1.00,
        "right": 1.30,
        "back": 0.75,
        "left": 1.15,
        "up": 0.60,
        "down": 1.45,
    }
    depths = {
        direction: np.full((size, size), 2.0 * biases[direction], dtype=np.float32)
        for direction in DIRECTIONS
    }
    originals = {direction: depth.copy() for direction, depth in depths.items()}

    def edge_values(grid, side):
        if side == "top":
            return grid[0, :]
        if side == "bottom":
            return grid[-1, :]
        if side == "left":
            return grid[:, 0]
        if side == "right":
            return grid[:, -1]
        raise ValueError(f"Unknown edge: {side}")

    def mean_log_seam_mismatch(maps):
        errors = []
        for first_face, first_side, second_face, second_side, reverse_second in FACE_SEAMS:
            first = edge_values(maps[first_face], first_side)
            second = edge_values(maps[second_face], second_side)
            if reverse_second:
                second = second[::-1]
            valid = (
                np.isfinite(first)
                & np.isfinite(second)
                & (first > 0.05)
                & (second > 0.05)
            )
            errors.extend(np.abs(np.log(first[valid] / second[valid])))
        assert errors
        return float(np.mean(errors))

    before = mean_log_seam_mismatch(depths)
    aligned, center_scales = align_depth_maps(depths)
    after = mean_log_seam_mismatch(aligned)

    assert after < before * 0.1
    assert set(aligned) == set(DIRECTIONS)
    assert set(center_scales) == set(DIRECTIONS)
    for direction in DIRECTIONS:
        assert aligned[direction].shape == depths[direction].shape
        assert np.isfinite(aligned[direction]).all()
        assert (aligned[direction] > 0).all()
        np.testing.assert_array_equal(depths[direction], originals[direction])

    geometric_mean_center_scale = np.exp(
        np.mean(np.log(list(center_scales.values())))
    )
    assert geometric_mean_center_scale == pytest.approx(1.0, abs=1e-6)



def test_stitch_surface_mesh_analytic_sphere_at_stride_3_is_seamless():
    """Regression: smooth sphere at stride=3 must not drop interior triangles.

    ``max_neighbor_jump`` is per cardinal pixel step. A stride-N triangle's
    diagonal can accumulate changes across both image axes, so its
    conservative log-depth bound is 2*N*max_neighbor_jump.
    """
    size, radius = 25, 2.0
    idx = np.arange(size, dtype=np.float64)
    cg, rg = np.meshgrid(idx, idx)
    x = 2.0 * (cg + 0.5) / size - 1.0
    y = 1.0 - 2.0 * (rg + 0.5) / size
    sphere_depth = (radius / np.sqrt(1.0 + x**2 + y**2)).astype(np.float32)

    views = {d: Image.new("RGB", (size, size), (40, 100, 180)) for d in DIRECTIONS}
    depth_maps = {d: sphere_depth.copy() for d in DIRECTIONS}

    points, colors, triangles, _ = stitch_surface_mesh(
        views, depth_maps, stride=3,
        seam_tolerance_m=0.15, seam_tolerance_ratio=0.0,
    )
    assert len(triangles) > 0

    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]],
        axis=0,
    )
    sorted_edges = np.sort(edges, axis=1)
    unique_edges, edge_inverse, counts = np.unique(
        sorted_edges,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    boundary_edges = int((counts == 1).sum())
    non_manifold = int((counts > 2).sum())

    assert non_manifold == 0, f"non-manifold edges: {non_manifold}"
    assert boundary_edges == 0, f"boundary edges: {boundary_edges}"

    # No two triangles should describe the same face, regardless of winding.
    canonical_faces = np.sort(triangles, axis=1)
    _, face_counts = np.unique(
        canonical_faces, axis=0, return_counts=True
    )
    duplicate_faces = int(np.sum(face_counts - 1))
    assert duplicate_faces == 0, f"duplicate faces: {duplicate_faces}"

    # Each shared edge must be traversed in opposite directions by its faces.
    edge_directions = np.where(
        edges[:, 0] < edges[:, 1], 1, -1
    )
    direction_sums = np.bincount(
        edge_inverse,
        weights=edge_directions,
        minlength=len(unique_edges),
    )
    shared_edges = counts == 2
    inconsistent_winding = int(
        np.sum(shared_edges & (direction_sums != 0))
    )
    assert inconsistent_winding == 0, (
        f"inconsistent shared-edge winding: {inconsistent_winding}"
    )

    # All triangles must belong to one connected surface component.
    parent = np.arange(len(points), dtype=np.int64)

    def find_root(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = int(parent[vertex])
        return int(vertex)

    for first, second in unique_edges:
        first_root = find_root(int(first))
        second_root = find_root(int(second))
        if first_root != second_root:
            parent[second_root] = first_root

    connected_components = len({
        find_root(int(vertex))
        for vertex in np.unique(triangles)
    })
    assert connected_components == 1, (
        f"expected one connected component, got {connected_components}"
    )

def test_stitch_surface_mesh_diagonal_gradient_at_stride_3():
    """Retain smooth diagonal gradients under the four-neighbour bound."""
    size = 25
    stride = 3
    slope = 0.045
    idx = np.arange(size, dtype=np.float64)
    columns, rows = np.meshgrid(idx, idx)
    depth = np.exp(slope * (rows + columns)).astype(np.float32)

    views = {
        direction: Image.new('RGB', (size, size), (40, 100, 180))
        for direction in DIRECTIONS
    }
    depth_maps = {direction: depth.copy() for direction in DIRECTIONS}

    points, colors, triangles, _ = stitch_surface_mesh(
        views,
        depth_maps,
        stride=stride,
        seam_tolerance_m=0.15,
        seam_tolerance_ratio=0.0,
        max_stretch=np.inf,
    )

    assert len(triangles) == 768
    assert np.isfinite(points).all()
    assert colors.shape == points.shape

    a, b, c = (points[triangles[:, i]] for i in range(3))
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert np.all(areas > 1e-12)


def test_stitch_surface_mesh_does_not_bridge_sharp_depth_step():
    """Reject triangles spanning a sharp depth discontinuity on every face."""
    size = 25
    depth = np.full((size, size), 2.0, dtype=np.float32)
    depth[:, size // 2:] = 4.0

    views = {
        direction: Image.new("RGB", (size, size), (40, 100, 180))
        for direction in DIRECTIONS
    }
    depth_maps = {
        direction: depth.copy()
        for direction in DIRECTIONS
    }

    points, colors, triangles, _ = stitch_surface_mesh(
        views,
        depth_maps,
        stride=3,
        seam_tolerance_m=0.15,
        seam_tolerance_ratio=0.0,
        max_stretch=np.inf,
    )

    assert len(triangles) > 0
    assert colors.shape == points.shape

    forward = {
        direction: np.asarray(get_face_basis(direction)[0], dtype=np.float64)
        for direction in DIRECTIONS
    }
    forward_matrix = np.stack([forward[d] for d in DIRECTIONS])

    triangle_points = points[triangles].astype(np.float64)
    centroids = triangle_points.mean(axis=1)
    face_indices = np.argmax(centroids @ forward_matrix.T, axis=1)

    projected_depths = np.empty((len(triangles), 3), dtype=np.float64)
    for face_index, direction in enumerate(DIRECTIONS):
        selected = face_indices == face_index
        if np.any(selected):
            projected_depths[selected] = (
                triangle_points[selected] @ forward[direction]
            )

    below_step = projected_depths < 3.0
    above_step = projected_depths > 3.0
    bridges_step = np.any(below_step, axis=1) & np.any(above_step, axis=1)
    assert not bridges_step.any()

    a, b, c = (triangle_points[:, index] for index in range(3))
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert np.all(np.isfinite(areas))
    assert np.all(areas > 1e-12)


def test_triangle_edge_einsum_lengths_match_numpy_norm_exactly():
    """The optimized edge-length calculation must preserve exact float32 results."""
    rng = np.random.default_rng(20261126)

    a = rng.normal(size=(31, 29, 3)).astype(np.float32)
    b = rng.normal(size=(31, 29, 3)).astype(np.float32)
    c = rng.normal(size=(31, 29, 3)).astype(np.float32)

    original = np.maximum.reduce(
        [
            np.linalg.norm(b - a, axis=-1),
            np.linalg.norm(c - b, axis=-1),
            np.linalg.norm(a - c, axis=-1),
        ]
    )

    optimized = np.sqrt(
        np.maximum.reduce(
            [
                np.einsum("...i,...i->...", b - a, b - a),
                np.einsum("...i,...i->...", c - b, c - b),
                np.einsum("...i,...i->...", a - c, a - c),
            ]
        )
    )

    np.testing.assert_array_equal(optimized, original)
