"""Tests for the structured mesh module.

Unit tests verify grid geometry, cell classification, neighbor lookup,
and obstacle handling. Integration tests verify that the mesh loads
correctly from the default clean room configuration.
"""

from itertools import pairwise

import numpy as np
import pytest
import yaml

from src.config import MAX_GROWTH_RATIO, Breakpoint, SimConfig, breakpoint_faces
from src.mesh import (
    BOUNDARY,
    FLUID,
    SOLID,
    Mesh,
    geometric_faces,
    ratio_for_wall_spacing,
    wall_spacing_for_ratio,
)


def _make_config(tmp_path, overrides: dict | None = None) -> SimConfig:
    """Write a YAML config and return a loaded SimConfig.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest tmp_path fixture directory.
    overrides : dict or None
        Keys to replace in the base config dict before writing.

    Returns
    -------
    SimConfig
        Loaded and validated configuration.
    """
    base = {
        "domain": {"width": 1.0, "height": 1.0, "nx": 10, "ny": 10},
        "fluid": {"density": 1.2, "viscosity": 1.81e-5, "temperature": 293.0},
        "particles": {
            "density": 1000.0,
            "sizes": [0.1e-6],
            "mean_free_path": 67.0e-9,
            "boundary_layer_thickness": 1.0e-3,
            "hepa_reference": {
                "diameters": [0.1e-6],
                "efficiencies": [0.99999],
            },
        },
        "solver": {
            "dt": 0.01,
            "t_end": 1.0,
            "output_interval": 10,
            "convergence_tol": 1.0e-6,
            "max_simple_iter": 100,
            "alpha_velocity": 0.7,
            "alpha_pressure": 0.3,
            "max_pressure_iter": 5000,
            "pressure_rtol": 1.0e-8,
        },
        "boundaries": {
            "top": {
                "type": "velocity_inlet",
                "location": "top",
                "x_start": 0.0,
                "x_end": 1.0,
                "velocity": 0.1,
            },
        },
        "obstacles": [],
        "sensors": [{"name": "center", "x": 0.5, "y": 0.5}],
        "thresholds": {"0.1e-6": 100.0},
    }
    if overrides:
        for key, val in overrides.items():
            base[key] = val
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(base, default_flow_style=False), encoding="utf-8")
    return SimConfig(str(path))


# ---------------------------------------------------------------------------
# Unit tests -- Grid geometry
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMeshGeometry:
    """Verify face coordinates, cell centers, and grid spacing."""

    def test_dx_dy_correct(self, tmp_path) -> None:
        """dx and dy match room dimensions divided by cell counts."""
        config = _make_config(
            tmp_path,
            overrides={"domain": {"width": 2.0, "height": 1.0, "nx": 20, "ny": 10}},
        )
        mesh = Mesh(config)
        assert mesh.dx == pytest.approx(0.1)
        assert mesh.dy == pytest.approx(0.1)

    def test_x_face_coordinates(self, tmp_path) -> None:
        """x face array has shape (nx+1,) with correct endpoints."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.x.shape == (11,)
        assert mesh.x[0] == pytest.approx(0.0)
        assert mesh.x[-1] == pytest.approx(1.0)

    def test_y_face_coordinates(self, tmp_path) -> None:
        """y face array has shape (ny+1,) with correct endpoints."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.y.shape == (11,)
        assert mesh.y[0] == pytest.approx(0.0)
        assert mesh.y[-1] == pytest.approx(1.0)

    def test_xc_cell_centers(self, tmp_path) -> None:
        """xc has shape (nx,) with values at cell centers."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.xc.shape == (10,)
        assert mesh.xc[0] == pytest.approx(0.05)
        assert mesh.xc[-1] == pytest.approx(0.95)

    def test_yc_cell_centers(self, tmp_path) -> None:
        """yc has shape (ny,) with values at cell centers."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.yc.shape == (10,)
        assert mesh.yc[0] == pytest.approx(0.05)
        assert mesh.yc[-1] == pytest.approx(0.95)

    def test_cell_type_shape_and_dtype(self, tmp_path) -> None:
        """cell_type has shape (ny, nx) and dtype int32."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.cell_type.shape == (10, 10)
        assert mesh.cell_type.dtype == np.int32

    def test_all_arrays_contiguous(self, tmp_path) -> None:
        """All arrays are C-contiguous."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.x.flags["C_CONTIGUOUS"]
        assert mesh.y.flags["C_CONTIGUOUS"]
        assert mesh.xc.flags["C_CONTIGUOUS"]
        assert mesh.yc.flags["C_CONTIGUOUS"]
        assert mesh.cell_type.flags["C_CONTIGUOUS"]


# ---------------------------------------------------------------------------
# Unit tests -- Cell classification
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCellClassification:
    """Verify FLUID, SOLID, and BOUNDARY classification logic."""

    def test_total_count_equals_nx_times_ny(self, tmp_path) -> None:
        """Total cells equals nx * ny."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        assert mesh.cell_type.size == 100

    def test_counts_sum_to_total(self, tmp_path) -> None:
        """FLUID + SOLID + BOUNDARY counts sum to total cell count."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        n_fluid = np.sum(mesh.cell_type == FLUID)
        n_solid = np.sum(mesh.cell_type == SOLID)
        n_boundary = np.sum(mesh.cell_type == BOUNDARY)
        assert n_fluid + n_solid + n_boundary == 100

    def test_no_obstacles_boundary_and_fluid(self, tmp_path) -> None:
        """With no obstacles, edge cells are BOUNDARY, interior are FLUID."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        # No SOLID cells
        assert np.sum(mesh.cell_type == SOLID) == 0
        # Edge cells: 4 sides minus 4 corners counted once = 4*10 - 4 = 36
        assert np.sum(mesh.cell_type == BOUNDARY) == 36
        # Interior: 8*8 = 64
        assert np.sum(mesh.cell_type == FLUID) == 64

    @pytest.mark.parametrize("edge", ["x_start", "x_end", "y_start", "y_end"])
    @pytest.mark.parametrize(
        ("fraction", "solid"),
        [(0.7e-9, True), (1.4e-9, False)],
        ids=["inside", "outside"],
    )
    def test_a_centre_within_one_part_in_a_billion_of_its_width_is_inside(
        self, tmp_path, edge: str, fraction: float, solid: bool
    ) -> None:
        """OBSTACLE_EDGE_TOLERANCE is 1e-9 of the cell's width (prompt 117, item b).

        One edge of the block [0.2, 0.6] x [0.2, 0.6] is moved to sit
        ``fraction`` of a cell width short of the centre of the cell it
        would otherwise just take, on the outside of that centre. Within 1e-9
        the cell is still the block's; beyond it, it is not. 0.7e-9 and
        1.4e-9 put a factor of two either way outside the cases. The number
        is a literal here, not the module's constant.
        """
        plain = Mesh(_make_config(tmp_path))
        # The cells the block takes on each axis are 2 to 5; the moved edge's
        # cell is the first (start) or the last (end) of them.
        index = 2 if edge.endswith("start") else 5
        centres, widths = (
            (plain.xc, plain.dx_cell) if edge[0] == "x" else (plain.yc, plain.dy_cell)
        )
        shift = fraction * widths[index]
        assert (shift <= 1.0e-9 * widths[index]) == solid
        block = {
            "name": "block",
            "x_start": 0.2,
            "x_end": 0.6,
            "y_start": 0.2,
            "y_end": 0.6,
        }
        block[edge] = float(
            centres[index] + (shift if edge.endswith("start") else -shift)
        )
        mesh = Mesh(_make_config(tmp_path, overrides={"obstacles": [block]}))
        taken = mesh.cell_type == SOLID
        cells = [2, 3, 4, 5] if solid else ([3, 4, 5] if index == 2 else [2, 3, 4])
        other = [2, 3, 4, 5]
        rows, columns = (other, cells) if edge[0] == "x" else (cells, other)
        expected = np.zeros_like(taken)
        expected[np.ix_(rows, columns)] = True
        assert np.array_equal(taken, expected)

    def test_obstacle_cell_is_solid(self, tmp_path) -> None:
        """A cell whose center falls inside an obstacle is SOLID."""
        # 10x10 grid on 1m x 1m domain, dx=dy=0.1
        # Cell centers at 0.05, 0.15, ..., 0.95
        # Obstacle from (0.2, 0.2) to (0.6, 0.6) should capture
        # centers at 0.25, 0.35, 0.45, 0.55 in both x and y
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "block",
                        "x_start": 0.2,
                        "x_end": 0.6,
                        "y_start": 0.2,
                        "y_end": 0.6,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        # Cell (i=2, j=2) has center (0.25, 0.25), inside obstacle
        assert mesh.cell_type[2, 2] == SOLID
        # Cell (i=5, j=5) has center (0.55, 0.55), inside obstacle
        assert mesh.cell_type[5, 5] == SOLID

    def test_cell_outside_obstacle_is_fluid(self, tmp_path) -> None:
        """A cell whose center is outside all obstacles is FLUID."""
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "block",
                        "x_start": 0.2,
                        "x_end": 0.6,
                        "y_start": 0.2,
                        "y_end": 0.6,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        # Cell (i=8, j=8) has center (0.85, 0.85), well outside
        assert mesh.cell_type[8, 8] == FLUID

    def test_cell_on_obstacle_edge_is_solid(self, tmp_path) -> None:
        """A cell whose center is exactly on the obstacle edge is SOLID.

        Obstacle uses closed interval [x_start, x_end].
        """
        # Obstacle x_end=0.55 matches center of cell i=5 (0.55)
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "block",
                        "x_start": 0.2,
                        "x_end": 0.55,
                        "y_start": 0.2,
                        "y_end": 0.55,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        assert mesh.cell_type[5, 5] == SOLID

    @pytest.mark.parametrize("edge", ["x_start", "x_end", "y_start", "y_end"])
    @pytest.mark.parametrize("ulps", [-4, 4])
    def test_edge_through_a_center_holds_within_rounding(
        self, tmp_path, edge: str, ulps: int
    ) -> None:
        """An obstacle edge a few ulps either side of a cell center still contains that center.

        Issue 51 D3: on the product mesh xc[57] is 2.3000000000000003 and the
        server rack ends at 2.3, so the inclusive comparison dropped the cell
        by one ulp. The edge is placed at the center of the block's first or
        last cell and moved four ulps in or out; the block must come out as
        the same 3 x 3 cells. Defect caught: the tolerance removed, or
        applied on fewer than all four edges.
        """
        plain = Mesh(_make_config(tmp_path))
        bounds = {
            "x_start": float(plain.xc[3]),
            "x_end": float(plain.xc[5]),
            "y_start": float(plain.yc[3]),
            "y_end": float(plain.yc[5]),
        }
        toward = np.inf if ulps > 0 else -np.inf
        for _ in range(abs(ulps)):
            bounds[edge] = float(np.nextafter(bounds[edge], toward))
        config = _make_config(
            tmp_path, overrides={"obstacles": [{"name": "block", **bounds}]}
        )
        mesh = Mesh(config)
        solid = mesh.cell_type == SOLID
        assert solid.sum() == 9
        assert solid[3:6, 3:6].all()

    @pytest.mark.parametrize("edge", ["x_start", "x_end", "y_start", "y_end"])
    def test_edge_a_tenth_of_a_cell_inside_excludes_the_center(
        self, tmp_path, edge: str
    ) -> None:
        """The tolerance is rounding, not a margin: a real tenth of a cell still excludes.

        Moving one edge a tenth of a cell width inward leaves the end cell's
        center outside the obstacle, so the block loses that row or column.
        """
        plain = Mesh(_make_config(tmp_path))
        bounds = {
            "x_start": float(plain.xc[3]),
            "x_end": float(plain.xc[5]),
            "y_start": float(plain.yc[3]),
            "y_end": float(plain.yc[5]),
        }
        sign = 1.0 if edge.endswith("start") else -1.0
        bounds[edge] += sign * 0.1 * float(plain.dx_cell[0])
        config = _make_config(
            tmp_path, overrides={"obstacles": [{"name": "block", **bounds}]}
        )
        assert (Mesh(config).cell_type == SOLID).sum() == 6

    def test_boundary_cell_on_edge_not_obstacle(self, tmp_path) -> None:
        """Edge cells not inside obstacles are BOUNDARY."""
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "block",
                        "x_start": 0.3,
                        "x_end": 0.7,
                        "y_start": 0.3,
                        "y_end": 0.7,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        # Bottom-left corner (i=0, j=0) is a domain edge, not in obstacle
        assert mesh.cell_type[0, 0] == BOUNDARY

    def test_obstacle_on_domain_edge_is_solid(self, tmp_path) -> None:
        """An obstacle touching the domain edge produces SOLID, not BOUNDARY."""
        # Obstacle at bottom-left corner, covering cells with centers
        # at (0.05, 0.05), (0.15, 0.05), (0.05, 0.15), (0.15, 0.15)
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "corner",
                        "x_start": 0.0,
                        "x_end": 0.2,
                        "y_start": 0.0,
                        "y_end": 0.2,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        # Cell (0, 0) center is (0.05, 0.05), inside obstacle
        assert mesh.cell_type[0, 0] == SOLID
        assert mesh.cell_type[1, 1] == SOLID

    def test_multiple_obstacles(self, tmp_path) -> None:
        """Multiple obstacles each produce SOLID cells independently."""
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "left",
                        "x_start": 0.0,
                        "x_end": 0.1,
                        "y_start": 0.0,
                        "y_end": 0.1,
                    },
                    {
                        "name": "right",
                        "x_start": 0.9,
                        "x_end": 1.0,
                        "y_start": 0.9,
                        "y_end": 1.0,
                    },
                ]
            },
        )
        mesh = Mesh(config)
        # Bottom-left obstacle: cell (0,0) center (0.05, 0.05) is inside
        assert mesh.cell_type[0, 0] == SOLID
        # Top-right obstacle: cell (9,9) center (0.95, 0.95) is inside
        assert mesh.cell_type[9, 9] == SOLID
        # Middle cell (5,5) center (0.55, 0.55) is FLUID
        assert mesh.cell_type[5, 5] == FLUID


# ---------------------------------------------------------------------------
# Unit tests -- is_fluid
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestIsFluid:
    """Verify is_fluid returns correct values and raises on out-of-range."""

    def test_fluid_cell_returns_true(self, tmp_path) -> None:
        """is_fluid returns True for a FLUID cell."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        # Interior cell (5, 5) with no obstacles is FLUID
        assert mesh.is_fluid(5, 5) is True

    def test_solid_cell_returns_false(self, tmp_path) -> None:
        """is_fluid returns False for a SOLID cell."""
        config = _make_config(
            tmp_path,
            overrides={
                "obstacles": [
                    {
                        "name": "block",
                        "x_start": 0.0,
                        "x_end": 1.0,
                        "y_start": 0.0,
                        "y_end": 1.0,
                    }
                ]
            },
        )
        mesh = Mesh(config)
        assert mesh.is_fluid(5, 5) is False

    def test_boundary_cell_returns_false(self, tmp_path) -> None:
        """is_fluid returns False for a BOUNDARY cell."""
        config = _make_config(tmp_path)
        mesh = Mesh(config)
        # Edge cell (0, 0) is BOUNDARY
        assert mesh.is_fluid(0, 0) is False

    def test_negative_index_raises(self, tmp_path) -> None:
        """Negative index raises IndexError."""
        mesh = Mesh(_make_config(tmp_path))
        with pytest.raises(IndexError):
            mesh.is_fluid(-1, 0)

    def test_i_too_large_raises(self, tmp_path) -> None:
        """i >= nx raises IndexError."""
        mesh = Mesh(_make_config(tmp_path))
        with pytest.raises(IndexError):
            mesh.is_fluid(10, 0)

    def test_j_too_large_raises(self, tmp_path) -> None:
        """j >= ny raises IndexError."""
        mesh = Mesh(_make_config(tmp_path))
        with pytest.raises(IndexError):
            mesh.is_fluid(0, 10)


# ---------------------------------------------------------------------------
# Unit tests -- get_neighbors
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGetNeighbors:
    """Verify neighbor lookup returns correct cells and raises on errors."""

    def test_interior_cell_has_four_neighbors(self, tmp_path) -> None:
        """An interior cell returns exactly 4 neighbors."""
        mesh = Mesh(_make_config(tmp_path))
        neighbors = mesh.get_neighbors(5, 5)
        assert len(neighbors) == 4

    def test_corner_cell_has_two_neighbors(self, tmp_path) -> None:
        """A corner cell returns exactly 2 neighbors."""
        mesh = Mesh(_make_config(tmp_path))
        neighbors = mesh.get_neighbors(0, 0)
        assert len(neighbors) == 2

    def test_edge_cell_has_three_neighbors(self, tmp_path) -> None:
        """A non-corner edge cell returns exactly 3 neighbors."""
        mesh = Mesh(_make_config(tmp_path))
        neighbors = mesh.get_neighbors(5, 0)
        assert len(neighbors) == 3

    def test_neighbors_within_bounds(self, tmp_path) -> None:
        """All returned neighbors are within grid bounds."""
        mesh = Mesh(_make_config(tmp_path))
        for i in range(10):
            for j in range(10):
                for ni, nj in mesh.get_neighbors(i, j):
                    assert 0 <= ni < 10
                    assert 0 <= nj < 10

    def test_out_of_range_raises(self, tmp_path) -> None:
        """Out-of-range input raises IndexError."""
        mesh = Mesh(_make_config(tmp_path))
        with pytest.raises(IndexError):
            mesh.get_neighbors(10, 5)
        with pytest.raises(IndexError):
            mesh.get_neighbors(5, -1)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestMeshIntegration:
    """Verify mesh works with the full default clean room config."""

    def test_default_config_loads(self) -> None:
        """Mesh initializes from clean_room_default.yaml without error."""
        config = SimConfig("configs/clean_room_default.yaml")
        mesh = Mesh(config)
        assert mesh.cell_type.shape == (120, 320)

    def test_default_config_shapes_and_dtypes(self) -> None:
        """Arrays from default config have correct shapes and dtypes."""
        config = SimConfig("configs/clean_room_default.yaml")
        mesh = Mesh(config)
        assert mesh.x.shape == (321,)
        assert mesh.y.shape == (121,)
        assert mesh.xc.shape == (320,)
        assert mesh.yc.shape == (120,)
        assert mesh.cell_type.dtype == np.int32

    def test_default_config_has_solid_cells(self) -> None:
        """Default config with 4 obstacles produces a reasonable SOLID count.

        The four obstacles occupy a known area of the domain. SOLID
        cell count should be in a plausible range based on the
        obstacle dimensions relative to the 320x120 grid.
        """
        config = SimConfig("configs/clean_room_default.yaml")
        mesh = Mesh(config)
        n_solid = int(np.sum(mesh.cell_type == SOLID))
        # Obstacles span a meaningful fraction of the domain
        assert n_solid > 100
        # But not the entire domain
        assert n_solid < 320 * 120 // 2

    def test_default_config_floor_cells_under_obstacles(self) -> None:
        """The four obstacles hold 156 floor cells, the count exact arithmetic gives.

        Issue 51 D3: on the 200x75 grid the server rack's end at 2.3 m was a
        cell center that rounded one ulp outside, and the inclusive comparison
        counted 98 of 99. On the product grid of step 8 (320x120, 2.5 cm cells)
        every obstacle edge is a face, and the columns are 32 (rack), 52
        (litho tool), 24 (etch chamber) and 48 (hood bench). The last column
        under the rack, centre 2.2875 m, is the one the edge tolerance keeps.
        """
        mesh = Mesh(SimConfig("configs/clean_room_default.yaml"))
        assert int(np.count_nonzero(mesh.cell_type[0] == SOLID)) == 156
        assert mesh.cell_type[0, 91] == SOLID
        assert mesh.cell_type[0, 92] != SOLID

    def test_default_config_counts_sum(self) -> None:
        """FLUID + SOLID + BOUNDARY equals total cells for default config."""
        config = SimConfig("configs/clean_room_default.yaml")
        mesh = Mesh(config)
        total = 320 * 120
        n_fluid = int(np.sum(mesh.cell_type == FLUID))
        n_solid = int(np.sum(mesh.cell_type == SOLID))
        n_boundary = int(np.sum(mesh.cell_type == BOUNDARY))
        assert n_fluid + n_solid + n_boundary == total


# ---------------------------------------------------------------------------
# Unit tests -- Non-uniform mesh (ECR-001 step 1, REQ-S11)
# ---------------------------------------------------------------------------


def _stretched(tmp_path, nx: int, ny: int, mesh: dict | None) -> Mesh:
    overrides = {"domain": {"width": 1.0, "height": 1.0, "nx": nx, "ny": ny}}
    if mesh is not None:
        overrides["mesh"] = mesh
    return Mesh(_make_config(tmp_path, overrides=overrides))


@pytest.mark.unit
class TestUniformArraysArePreserved:
    """Ratio 1 must reproduce the historical arrays bit for bit, not approximately."""

    def test_no_mesh_section_is_uniform(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 40, 20, None)
        assert mesh.is_uniform
        assert mesh.stretch_ratio_x == 1.0 and mesh.stretch_ratio_y == 1.0
        assert mesh.min_spacing_x == 1.0 / 40 and mesh.min_spacing_y == 1.0 / 20

    def test_ratio_exactly_one_matches_no_section_bit_for_bit(self, tmp_path) -> None:
        plain = _stretched(tmp_path, 40, 20, None)
        explicit = _stretched(
            tmp_path, 40, 20, {"x": {"stretch_ratio": 1.0}, "y": {"stretch_ratio": 1.0}}
        )
        for name in ("x", "y", "xc", "yc", "dx_cell", "dy_cell", "dx_face", "dy_face"):
            assert np.array_equal(getattr(plain, name), getattr(explicit, name)), name
        assert plain.dx == explicit.dx and plain.dy == explicit.dy

    def test_uniform_arrays_are_the_linspace_construction(self, tmp_path) -> None:
        """The exact expressions the mesh has always used."""
        mesh = _stretched(tmp_path, 40, 20, {"x": {"stretch_ratio": 1.0}})
        assert np.array_equal(mesh.x, np.linspace(0.0, 1.0, 41))
        assert np.array_equal(mesh.y, np.linspace(0.0, 1.0, 21))
        assert np.array_equal(mesh.xc, mesh.x[:-1] + mesh.dx / 2.0)
        assert np.array_equal(mesh.yc, mesh.y[:-1] + mesh.dy / 2.0)

    def test_min_wall_spacing_equal_to_uniform_is_uniform(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 40, 20, {"x": {"min_wall_spacing": 1.0 / 40}})
        assert mesh.stretch_ratio_x == 1.0
        assert np.array_equal(mesh.x, np.linspace(0.0, 1.0, 41))


@pytest.mark.unit
class TestGeometricClustering:
    """Closure exact, distribution symmetric, ratio honoured, derived spacing reported."""

    def test_new_arrays_have_the_documented_shapes(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 12, 7, {"x": {"stretch_ratio": 1.1}})
        assert mesh.dx_cell.shape == (12,) and mesh.dy_cell.shape == (7,)
        assert mesh.dx_face.shape == (13,) and mesh.dy_face.shape == (8,)

    @pytest.mark.parametrize("n", [4, 5, 40, 41])
    def test_closes_on_the_domain_length_exactly(self, tmp_path, n) -> None:
        faces = geometric_faces(1.0, n, 1.05)
        assert faces[0] == 0.0
        assert faces[-1] == 1.0
        assert np.all(np.diff(faces) > 0)
        mesh = _stretched(tmp_path, n, 4, {"x": {"stretch_ratio": 1.05}})
        assert mesh.x[-1] == 1.0 and mesh.x[0] == 0.0
        assert mesh.dx_cell.sum() == pytest.approx(1.0, rel=0, abs=1e-15)

    @pytest.mark.parametrize("n", [4, 5, 40, 41])
    def test_distribution_is_symmetric(self, tmp_path, n) -> None:
        mesh = _stretched(tmp_path, n, 4, {"x": {"stretch_ratio": 1.05}})
        np.testing.assert_allclose(mesh.x + mesh.x[::-1], 1.0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(mesh.dx_cell, mesh.dx_cell[::-1], rtol=1e-14)
        np.testing.assert_allclose(mesh.xc, 1.0 - mesh.xc[::-1], rtol=0, atol=1e-15)

    def test_adjacent_widths_grow_by_the_ratio_from_each_wall(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 40, 4, {"x": {"stretch_ratio": 1.05}})
        left = mesh.dx_cell[:20]
        np.testing.assert_allclose(left[1:] / left[:-1], 1.05, rtol=1e-12)
        assert mesh.stretch_ratio_x == 1.05
        assert mesh.min_spacing_x == mesh.dx_cell[0]

    def test_ecr_case_ratio_1_05_derives_the_wall_spacing(self, tmp_path) -> None:
        """ECR-001 criterion 2 names ratio 1.05 and spacing 0.1 of uniform together.

        At ny = 40 they cannot both hold: with the ratio specified the closed
        form gives 0.605 of the uniform spacing. The number is asserted so the
        over-determination is on record rather than assumed away.
        """
        mesh = _stretched(tmp_path, 8, 40, {"y": {"stretch_ratio": 1.05}})
        uniform = 1.0 / 40
        expected = 0.5 * (1.05 - 1.0) / (1.05**20 - 1.0)
        assert mesh.min_spacing_y == pytest.approx(expected, rel=1e-13)
        assert mesh.min_spacing_y / uniform == pytest.approx(0.605, abs=0.001)

    def test_ecr_case_spacing_0_1_derives_the_ratio(self, tmp_path) -> None:
        """The other reading of criterion 2: wall spacing 0.1 L/ny at ny = 40."""
        target = 0.1 / 40
        mesh = _stretched(tmp_path, 8, 40, {"y": {"min_wall_spacing": target}})
        assert mesh.min_spacing_y == pytest.approx(target, rel=1e-12)
        assert mesh.stretch_ratio_y == pytest.approx(1.205, abs=0.005)
        assert mesh.y[-1] == 1.0
        np.testing.assert_allclose(mesh.y + mesh.y[::-1], 1.0, rtol=0, atol=1e-15)
        assert wall_spacing_for_ratio(1.0, 40, mesh.stretch_ratio_y) == pytest.approx(
            target, rel=1e-12
        )

    def test_ratio_and_spacing_round_trip(self) -> None:
        for n in (6, 7, 40):
            for ratio in (1.01, 1.05, 1.3):
                h = wall_spacing_for_ratio(1.0, n, ratio)
                assert ratio_for_wall_spacing(1.0, n, h) == pytest.approx(
                    ratio, rel=1e-12
                )

    def test_centers_are_face_midpoints(self, tmp_path) -> None:
        mesh = _stretched(
            tmp_path,
            40,
            20,
            {"x": {"stretch_ratio": 1.05}, "y": {"stretch_ratio": 1.2}},
        )
        assert np.array_equal(mesh.xc, 0.5 * (mesh.x[:-1] + mesh.x[1:]))
        assert np.array_equal(mesh.yc, 0.5 * (mesh.y[:-1] + mesh.y[1:]))

    def test_face_distances_convention(self, tmp_path) -> None:
        mesh = _stretched(
            tmp_path, 10, 6, {"x": {"stretch_ratio": 1.1}, "y": {"stretch_ratio": 1.1}}
        )
        for faces, centers, face_d in (
            (mesh.x, mesh.xc, mesh.dx_face),
            (mesh.y, mesh.yc, mesh.dy_face),
        ):
            assert face_d[0] == centers[0] - faces[0]
            assert face_d[-1] == faces[-1] - centers[-1]
            assert np.array_equal(face_d[1:-1], np.diff(centers))
            assert face_d[0] == pytest.approx(0.5 * (faces[1] - faces[0]))

    def test_axes_are_independent(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 20, 20, {"x": {"stretch_ratio": 1.1}})
        assert not mesh.is_uniform
        assert mesh.stretch_ratio_x == 1.1 and mesh.stretch_ratio_y == 1.0
        assert np.array_equal(mesh.y, np.linspace(0.0, 1.0, 21))
        assert not np.allclose(np.diff(mesh.dx_cell), 0.0)

    def test_cell_type_ignores_stretching_without_obstacles(self, tmp_path) -> None:
        plain = _stretched(tmp_path, 12, 8, None)
        clustered = _stretched(tmp_path, 12, 8, {"x": {"stretch_ratio": 1.3}})
        assert np.array_equal(plain.cell_type, clustered.cell_type)

    def test_dx_dy_scalars_stay_the_mean_spacing(self, tmp_path) -> None:
        mesh = _stretched(tmp_path, 10, 5, {"x": {"stretch_ratio": 1.3}})
        assert mesh.dx == 0.1 and mesh.dy == 0.2
        assert mesh.dx_cell.mean() == pytest.approx(mesh.dx)


@pytest.mark.unit
class TestWallSpacingRefusals:
    """The wall-spacing helpers' ratio-1 shortcut and their refusals."""

    @pytest.mark.parametrize("length, n", [(1.0, 10), (2.5, 8), (3.0, 3)])
    def test_unit_ratio_is_the_uniform_cell(self, length: float, n: int) -> None:
        """A ratio of exactly 1 returns L / n without the closed form's 0 / 0."""
        assert wall_spacing_for_ratio(length, n, 1.0) == length / n

    @pytest.mark.parametrize("spacing", [0.0, -0.01, 0.2])
    def test_spacing_outside_zero_to_uniform_is_refused(self, spacing: float) -> None:
        """A wall cell wider than the uniform one, or not positive, has no ratio."""
        with pytest.raises(ValueError, match=r"wall spacing must lie in \(0, 0\.1\]"):
            ratio_for_wall_spacing(1.0, 10, spacing)

    @pytest.mark.parametrize("n", [1, 2])
    def test_clustering_needs_three_cells(self, n: int) -> None:
        """Two halves of one cell each cannot cluster toward both walls."""
        with pytest.raises(ValueError, match="at least 3 cells per axis"):
            ratio_for_wall_spacing(1.0, n, 0.25 / n)


# ---------------------------------------------------------------------------
# Unit tests -- Interior clustering between breakpoints (ADR-014 decision 11)
# ---------------------------------------------------------------------------

# A body face at 0.4 and 0.6 on a unit axis: fine there, coarse at the walls,
# a coarser band inside the body.
BREAKS = [(0.0, 0.05), (0.4, 0.01), (0.5, 0.02), (0.6, 0.01), (1.0, 0.05)]


def _points(pairs: list[tuple[float, float]]) -> list[Breakpoint]:
    return [Breakpoint(at=a, spacing=s) for a, s in pairs]


def _clustered(tmp_path, x: list | None, y: list | None, **domain: object) -> Mesh:
    """A unit-square mesh with breakpoints on the axes given, counts derived."""
    nx = len(breakpoint_faces(_points(x))) - 1 if x else 10
    ny = len(breakpoint_faces(_points(y))) - 1 if y else 10
    mesh: dict = {}
    if x:
        mesh["x"] = {"breakpoints": [{"at": a, "spacing": s} for a, s in x]}
    if y:
        mesh["y"] = {"breakpoints": [{"at": a, "spacing": s} for a, s in y]}
    overrides = {
        "domain": {"width": 1.0, "height": 1.0, "nx": nx, "ny": ny},
        "mesh": mesh,
        **domain,
    }
    return Mesh(_make_config(tmp_path, overrides=overrides))


@pytest.mark.unit
class TestInteriorClustering:
    """Breakpoints with a spacing at each and geometric growth between."""

    def test_every_breakpoint_is_a_face_exactly(self, tmp_path) -> None:
        mesh = _clustered(tmp_path, BREAKS, BREAKS)
        for faces in (mesh.x, mesh.y):
            for at, _spacing in BREAKS:
                assert at in faces.tolist()
            assert faces[0] == 0.0 and faces[-1] == 1.0
            assert np.all(np.diff(faces) > 0.0)

    def test_the_finer_end_keeps_its_spacing_and_none_exceeds_the_coarser(
        self, tmp_path
    ) -> None:
        """Per segment: the finer end's width is its spacing to rounding, every
        width at most the coarser end's spacing, the widths geometric."""
        mesh = _clustered(tmp_path, BREAKS, None)
        faces = mesh.x
        for (a, h_a), (b, h_b) in pairwise(BREAKS):
            inside = (faces >= a) & (faces <= b)
            widths = np.diff(faces[inside])
            fine = widths[0] if h_a <= h_b else widths[-1]
            assert fine == pytest.approx(min(h_a, h_b), rel=1e-12)
            assert np.all(widths <= max(h_a, h_b) * (1.0 + 1e-12))
            ratios = widths[1:] / widths[:-1]
            assert np.allclose(ratios, ratios[0], rtol=1e-9)

    def test_adjacent_widths_stay_under_the_cap(self, tmp_path) -> None:
        mesh = _clustered(tmp_path, BREAKS, BREAKS)
        widths = mesh.dx_cell
        jumps = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
        assert jumps.max() <= MAX_GROWTH_RATIO
        assert mesh.stretch_ratio_x == pytest.approx(jumps.max(), rel=1e-15)
        assert mesh.min_spacing_x == pytest.approx(0.01, rel=1e-12)

    def test_centres_are_midpoints_and_the_stencil_lengths_follow(
        self, tmp_path
    ) -> None:
        mesh = _clustered(tmp_path, BREAKS, None)
        assert not mesh.is_uniform
        assert np.array_equal(mesh.xc, 0.5 * (mesh.x[:-1] + mesh.x[1:]))
        assert np.array_equal(mesh.dx_cell, np.diff(mesh.x))
        assert mesh.dx_face[0] == mesh.xc[0] and mesh.dx_face[-1] == 1.0 - mesh.xc[-1]
        assert np.array_equal(mesh.dx_face[1:-1], np.diff(mesh.xc))

    def test_equal_spacings_give_equal_widths_off_the_uniform_path(
        self, tmp_path
    ) -> None:
        """No wider than the spacing: 1 / 0.3 needs 4 cells of 0.25."""
        mesh = _clustered(tmp_path, [(0.0, 0.3), (1.0, 0.3)], None)
        assert mesh.dx_cell.tolist() == [0.25] * 4
        assert not mesh.is_uniform
        assert np.array_equal(mesh.xc, 0.5 * (mesh.x[:-1] + mesh.x[1:]))

    def test_an_obstacle_on_breakpoints_takes_exactly_its_cells(self, tmp_path) -> None:
        block = {
            "name": "body",
            "x_start": 0.4,
            "x_end": 0.6,
            "y_start": 0.4,
            "y_end": 0.6,
        }
        mesh = _clustered(
            tmp_path,
            BREAKS,
            BREAKS,
            obstacles=[block],
            sensors=[{"name": "corner", "x": 0.2, "y": 0.2}],
        )
        solid = mesh.cell_type == SOLID
        inside_x = (mesh.xc > 0.4) & (mesh.xc < 0.6)
        inside_y = (mesh.yc > 0.4) & (mesh.yc < 0.6)
        assert np.array_equal(solid, inside_y[:, None] & inside_x[None, :])

    def test_the_config_holds_the_faces_the_mesh_takes(self, tmp_path) -> None:
        mesh = _clustered(tmp_path, BREAKS, None)
        assert np.array_equal(mesh.x, np.array(breakpoint_faces(_points(BREAKS))))
