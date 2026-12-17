import math
from fractions import Fraction

import pytest
from PIL import Image

from panoptic.core.databases.data.models import DataCommit, InstanceValue, Sha1Value
from panoptic.core.project.project import Project
from panoptic.models.action_models import ActionContext

from PanopticGeo.main import (
    GPS_IFD, CoordinateSource, ExtractGpsTask, GeoPlugin, exif_position, layout, mercator,
    parse_coordinates,
)

EIFFEL = (48.8584, 2.2945)
LOUVRE = (48.8606, 2.3376)
SYDNEY = (-33.8568, 151.2153)


@pytest.mark.parametrize('text, expected', [
    ('48.8584, 2.2945', EIFFEL),
    ('48.8584 2.2945', EIFFEL),
    ('48.8584;2.2945', EIFFEL),
    ('48,8584 2,2945', EIFFEL),
    ('48,8584; 2,2945', EIFFEL),
    ('-33.8568, 151.2153', SYDNEY),
    ('POINT(2.2945 48.8584)', EIFFEL),
    ('48°51\'30.2"N 2°17\'40.2"E', (48.85839, 2.29450)),
    ('N 48°51\'30.2" E 2°17\'40.2"', (48.85839, 2.29450)),
    ('S 33°51\'24.5" E 151°12\'55.1"', (-33.85681, 151.21531)),
    ('2°17\'40.2"E, 48°51\'30.2"N', (48.85839, 2.29450)),
    ('48°51\'N 2°17\'O', (48.85, -2.28333)),
    ('48.8584° N, 2.2945° W', (48.8584, -2.2945)),
])
def test_parse_coordinates(text, expected):
    lat, lon = parse_coordinates(text)
    assert lat == pytest.approx(expected[0], abs=1e-4)
    assert lon == pytest.approx(expected[1], abs=1e-4)


@pytest.mark.parametrize('text', ['', 'Paris', '48.8584', '1, 2, 3', '91, 0', '0, 181', None, 12])
def test_parse_coordinates_rejects(text):
    assert parse_coordinates(text) is None


def test_layout_fits_disc_and_keeps_geography():
    points = layout({'eiffel': EIFFEL, 'louvre': LOUVRE, 'sydney': SYDNEY}, spread_duplicates=False)
    assert max(math.hypot(x, y) for x, y in points.values()) == pytest.approx(100)
    assert points['sydney'][1] < points['eiffel'][1]  # south is down
    assert points['sydney'][0] > points['eiffel'][0]  # east is right

    # same scale on both axes: map distances keep the Mercator proportions
    (ex, ey), (lx, ly) = mercator(*EIFFEL), mercator(*LOUVRE)
    (px, py), (qx, qy) = points['eiffel'], points['louvre']
    assert (qx - px) / (qy - py) == pytest.approx((lx - ex) / (ly - ey))


def test_layout_across_antimeridian():
    points = layout({'fiji': (-17.7, 178.0), 'samoa': (-13.8, -172.1)}, spread_duplicates=False)
    # 10° apart across the antimeridian, not 350° the other way round the world
    assert points['samoa'][0] > points['fiji'][0]
    assert abs(points['samoa'][0] - points['fiji'][0]) < 3 * abs(points['samoa'][1] - points['fiji'][1])


def test_layout_spreads_duplicates():
    positions = {f'{i}': EIFFEL for i in range(10)} | {'louvre': LOUVRE}
    stacked = layout(positions, spread_duplicates=False)
    spread = layout(positions, spread_duplicates=True, spacing=1.0)
    assert len({stacked[str(i)] for i in range(10)}) == 1
    assert len({spread[str(i)] for i in range(10)}) == 10
    center = stacked['0']
    assert all(math.dist(spread[str(i)], center) <= 3.01 for i in range(10))
    assert spread['louvre'] == stacked['louvre']


def test_single_point_layout():
    assert layout({'a': EIFFEL}) == {'a': (0.0, 0.0)}


# --- On a real project ---------------------------------------------------------------------------

def _gps_exif(lat, lon):
    def rational(value):
        d = int(value)
        m = int((value - d) * 60)
        s = Fraction(round(((value - d) * 60 - m) * 60 * 1000), 1000)
        return (Fraction(d), Fraction(m), s)

    exif = Image.Exif()
    exif.get_ifd(GPS_IFD).update({
        1: 'N' if lat >= 0 else 'S', 2: rational(abs(lat)),
        3: 'E' if lon >= 0 else 'W', 4: rational(abs(lon)),
    })
    return exif


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / 'images'
    folder.mkdir()
    for name, color, gps in [('eiffel', 'red', EIFFEL), ('louvre', 'green', LOUVRE),
                             ('sydney', 'blue', SYDNEY), ('nogps', 'yellow', None)]:
        image = Image.new('RGB', (32, 24), color)
        image.save(folder / f'{name}.jpg', exif=_gps_exif(*gps) if gps else Image.Exif())
    return folder


@pytest.fixture
def project(tmp_path, images):
    p = Project(tmp_path / 'proj')
    p.start()
    p.import_folder(str(images)).wait()
    yield p
    p.close()


@pytest.fixture
def plugin(project):
    return GeoPlugin('PanopticGeo', project.make_plugin_interface('PanopticGeo'), '')


def _sha1_by_name(project):
    return {f.name.split('.')[0]: f.sha1 for f in project.get_files()}


def _map_points(result):
    data = result.value['data']
    return {data[i]: (data[i + 1], data[i + 2]) for i in range(0, len(data), 3)}


def test_exif_position(images):
    lat, lon = exif_position(str(images / 'sydney.jpg'))
    assert (lat, lon) == pytest.approx(SYDNEY, abs=1e-5)
    assert exif_position(str(images / 'nogps.jpg')) is None


def test_geo_map_from_exif(project, plugin):
    sha1s = _sha1_by_name(project)
    result = plugin.geo_map(ActionContext(), source=CoordinateSource.exif)

    points = _map_points(result)
    assert set(points) == {sha1s['eiffel'], sha1s['louvre'], sha1s['sydney']}
    assert '1 of 4 images' in result.notifs[0].message
    assert project.get_maps(id=result.value['id'])

    props = {p.name: p for p in project.get_properties()}
    values = {(v.property_id, v.sha1): v.value for v in project.get_sha1_values()}
    assert values[(props['gps_latitude'].id, sha1s['louvre'])] == pytest.approx(LOUVRE[0], abs=1e-5)
    assert values[(props['gps_longitude'].id, sha1s['louvre'])] == pytest.approx(LOUVRE[1], abs=1e-5)


def test_geo_map_reads_stored_gps_second_time(project, plugin, monkeypatch):
    plugin.geo_map(ActionContext(), source=CoordinateSource.exif)
    monkeypatch.setattr('PanopticGeo.main.read_exif_positions', lambda paths: pytest.fail(f're-read {paths}'))
    assert len(_map_points(plugin.geo_map(ActionContext(), source=CoordinateSource.exif))) == 3


def test_extract_gps_task(project, plugin):
    sha1s = _sha1_by_name(project)
    task = plugin.project.add_task(ExtractGpsTask(plugin, list(sha1s.values())))
    task.wait()
    assert (task.state.total, task.state.done, task.state.failed) == (4, 3, 1)
    lat = next(p for p in project.get_properties() if p.name == 'gps_latitude')
    stored = {v.sha1: v.value for v in project.get_sha1_values(property_id=lat.id)}
    assert stored == pytest.approx({sha1s[n]: p[0] for n, p in
                                    (('eiffel', EIFFEL), ('louvre', LOUVRE), ('sydney', SYDNEY))}, abs=1e-5)
    assert lat.property_group_id is not None


def test_extract_gps_action_queues_task(plugin):
    result = plugin.extract_gps(ActionContext())
    assert result.task_id


def test_geo_map_from_two_number_properties(project, plugin):
    sha1s = _sha1_by_name(project)
    lat = plugin.project.add_property('lat', 'number', 'sha1')
    lon = plugin.project.add_property('lon', 'number', 'sha1')
    plugin.project.apply_commit(DataCommit(sha1_values=[
        Sha1Value(property_id=prop.id, sha1=sha1s[name], value=value)
        for name, position in (('eiffel', EIFFEL), ('sydney', SYDNEY))
        for prop, value in zip((lat, lon), position)
    ]))
    result = plugin.geo_map(ActionContext(), source=CoordinateSource.two_properties,
                            latitude=lat.id, longitude=lon.id)
    points = _map_points(result)
    assert set(points) == {sha1s['eiffel'], sha1s['sydney']}
    assert result.value['name'] == 'geo: lat / lon'


def test_geo_map_from_instance_text_property(project, plugin):
    sha1s = _sha1_by_name(project)
    instance_by_sha1 = {i.sha1: i.id for i in project.get_instances()}
    coords = plugin.project.add_property('coords', 'text', 'id')
    plugin.project.apply_commit(DataCommit(instance_values=[
        InstanceValue(property_id=coords.id, instance_id=instance_by_sha1[sha1s[name]], value=text)
        for name, text in (('eiffel', '48.8584, 2.2945'), ('louvre', '48°51\'38"N 2°20\'15"E'),
                           ('sydney', 'not a place'))
    ]))
    result = plugin.geo_map(ActionContext(), source=CoordinateSource.one_property, coordinates=coords.id)
    assert set(_map_points(result)) == {sha1s['eiffel'], sha1s['louvre']}


def test_geo_map_respects_selection(project, plugin):
    sha1s = _sha1_by_name(project)
    selected = [i.id for i in project.get_instances() if i.sha1 in (sha1s['eiffel'], sha1s['louvre'])]
    result = plugin.geo_map(ActionContext(instance_ids=selected), source=CoordinateSource.exif)
    assert set(_map_points(result)) == {sha1s['eiffel'], sha1s['louvre']}
    assert not result.notifs


def test_geo_map_without_coordinates(project, plugin):
    nogps = _sha1_by_name(project)['nogps']
    selected = [i.id for i in project.get_instances() if i.sha1 == nogps]
    result = plugin.geo_map(ActionContext(instance_ids=selected), source=CoordinateSource.exif)
    assert result.value is None
    assert result.notifs[0].type.name == 'ERROR'


def test_geo_map_action_is_registered(plugin):
    desc = next(f for f in plugin.registered_functions if f.name == 'geo_map')
    params = {p.name: p for p in desc.params}
    assert params['source'].type == 'enum'
    assert params['latitude'].type == 'property'
    assert params['coordinates'].type == 'property'
    assert all(p.visible_if is None for p in desc.params)
    assert 'map' in desc.hooks


def test_geo_map_accepts_emptied_spacing(project, plugin):
    result = plugin.geo_map(ActionContext(), source=CoordinateSource.exif, duplicate_spacing='')
    assert len(_map_points(result)) == 3
