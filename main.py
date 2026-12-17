import math
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

import msgspec
from PIL import Image

from panoptic.core.databases.data.models import DataCommit, Property, Sha1Value
from panoptic.core.databases.media.models import Map
from panoptic.core.plugin.plugin import APlugin
from panoptic.core.task.task import Task
from panoptic.models.action_models import ActionContext, ActionResult, Notif, NotifType, PropertyId

LATITUDE_PROPERTY = 'gps_latitude'
LONGITUDE_PROPERTY = 'gps_longitude'
PROPERTY_GROUP = 'Geo'
BATCH_SIZE = 200
IO_WORKERS = 8
MAP_RADIUS = 100
# Web Mercator is undefined at the poles; tile servers cut it here
MAX_MERCATOR_LAT = 85.05112878
GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))

GPS_IFD = 0x8825
GPS_LATITUDE_REF, GPS_LATITUDE, GPS_LONGITUDE_REF, GPS_LONGITUDE = 1, 2, 3, 4


class CoordinateSource(Enum):
    two_properties = 'Latitude + longitude properties'
    one_property = 'One "lat, lon" text property'
    exif = 'GPS of the files (EXIF)'


class GeoPlugin(APlugin):
    """
    Places images on a geographic map in the spatial view, from coordinates stored in properties
    or read from the GPS metadata (EXIF) of the files.
    """

    def __init__(self, name: str, project, plugin_path: str):
        super().__init__(name=name, project=project, plugin_path=plugin_path)
        self._props_lock = threading.Lock()
        self._without_gps: set[str] = set()
        self.add_action_easy(self.extract_gps, ['execute'])
        self.add_action_easy(self.geo_map, ['map', 'execute'], visible_if={
            'latitude': {'source': [CoordinateSource.two_properties]},
            'longitude': {'source': [CoordinateSource.two_properties]},
            'coordinates': {'source': [CoordinateSource.one_property]},
            'duplicate_spacing': {'spread_duplicates': [True]},
        })

    def extract_gps(self, context: ActionContext) -> ActionResult:
        """Read the GPS position in the EXIF metadata of the selected images and store it in the gps_latitude and gps_longitude properties."""
        sha1s = self._get_sha1s(context)
        task = self.project.add_task(ExtractGpsTask(self, sha1s)) if sha1s else None
        return ActionResult(task_id=task.id if task else None, notifs=[Notif(
            NotifType.INFO, name='extract_gps',
            message=f'Started reading the GPS position of {len(sha1s)} images',
        )])

    def geo_map(self, context: ActionContext,
                source: CoordinateSource = CoordinateSource.two_properties,
                latitude: PropertyId = None, longitude: PropertyId = None,
                coordinates: PropertyId = None, spread_duplicates: bool = True,
                duplicate_spacing: float = 1.0, map_name: str = '') -> ActionResult:
        """Create a spatial view placing images by their geographic position (Web Mercator projection, north up).
        @source: where the coordinates are read from
        @latitude: number property holding the latitudes, in decimal degrees
        @longitude: number property holding the longitudes, in decimal degrees
        @coordinates: text property holding both, e.g. "48.8584, 2.2945" or 48°51'30"N 2°17'40"E
        @spread_duplicates: lay out the images sharing the same position on a small spiral around it instead of stacking them
        @duplicate_spacing: distance between those images (the map has a radius of 100)
        @map_name: name for the saved map (auto-generated if empty)
        """
        sha1s = self._get_sha1s(context)
        try:
            positions, default_name = self._read_positions(context, sha1s, source, latitude, longitude, coordinates)
        except ValueError as e:
            return ActionResult(notifs=[Notif(NotifType.ERROR, name='geo_map', message=str(e))])
        if not positions:
            return ActionResult(notifs=[Notif(
                NotifType.ERROR, name='geo_map',
                message=f'None of the {len(sha1s)} images has valid coordinates',
            )])

        points = layout(positions, spread_duplicates, duplicate_spacing)
        flat = [v for sha1, (x, y) in points.items() for v in (sha1, x, y)]
        point_map = self.project.upsert_map(Map(
            id=-1, source=self.name, name=map_name or default_name,
            key='sha1', count=len(points), data=flat,
        ))
        notifs = None
        missing = len(sha1s) - len(positions)
        if missing:
            notifs = [Notif(NotifType.WARNING, name='geo_map',
                            message=f'{missing} of {len(sha1s)} images have no valid coordinates and are not on the map')]
        return ActionResult(value=msgspec.structs.asdict(point_map), notifs=notifs)

    def _read_positions(self, context, sha1s, source, latitude, longitude, coordinates):
        if source == CoordinateSource.exif:
            return self._ensure_gps(sha1s), 'geo: EXIF GPS'

        if source == CoordinateSource.one_property:
            prop = self._get_property(coordinates, 'coordinates')
            values = self._read_property(prop, context)
            parsed = {s: parse_coordinates(v) for s, v in values.items() if s in sha1s}
            return {s: p for s, p in parsed.items() if p}, f'geo: {prop.name}'

        lat_prop = self._get_property(latitude, 'latitude')
        lon_prop = self._get_property(longitude, 'longitude')
        lats = self._read_property(lat_prop, context)
        lons = self._read_property(lon_prop, context)
        positions = {}
        for sha1 in sha1s:
            position = valid_position(to_float(lats.get(sha1)), to_float(lons.get(sha1)))
            if position:
                positions[sha1] = position
        return positions, f'geo: {lat_prop.name} / {lon_prop.name}'

    def _get_property(self, property_id, label: str) -> Property:
        props = self.project.get_properties(id=[int(property_id)]) if property_id is not None else []
        if not props:
            raise ValueError(f'Choose the {label} property')
        return props[0]

    def _read_property(self, prop: Property, context: ActionContext) -> dict:
        """{sha1: value} of a property, whatever its mode; the first instance with a value wins."""
        instances = self._get_instances(context)
        if prop.mode == 'sha1':
            sha1s = list({i.sha1 for i in instances if i.sha1})
            return {v.sha1: v.value for v in self.project.get_sha1_values(property_id=prop.id, sha1=sha1s)
                    if v.value is not None}

        if prop.mode == 'file':
            key_to_sha1 = {i.file_id: i.sha1 for i in instances if i.file_id is not None}
            values = self.project.get_file_values(property_id=prop.id, file_id=list(key_to_sha1))
            keyed = ((v.file_id, v.value) for v in values)
        else:
            key_to_sha1 = {i.id: i.sha1 for i in instances}
            values = self.project.get_instance_values(property_id=prop.id, instance_id=list(key_to_sha1))
            keyed = ((v.instance_id, v.value) for v in values)
        result = {}
        for key, value in keyed:
            sha1 = key_to_sha1.get(key)
            if sha1 and value is not None:
                result.setdefault(sha1, value)
        return result

    def extract_and_save(self, sha1s: list[str]) -> dict[str, tuple[float, float]]:
        positions = read_exif_positions(self._local_paths(sha1s))
        self._without_gps.update(s for s in sha1s if s not in positions)
        self._save_positions(positions)
        return positions

    def _ensure_gps(self, sha1s: list[str]) -> dict[str, tuple[float, float]]:
        """Stored GPS positions of `sha1s`, reading the EXIF of the files not read yet."""
        positions = self._read_stored_gps(sha1s)
        missing = [s for s in sha1s if s not in positions and s not in self._without_gps]
        if missing:
            positions.update(self.extract_and_save(missing))
        return positions

    def _read_stored_gps(self, sha1s: list[str]) -> dict[str, tuple[float, float]]:
        props = self._get_gps_properties(create=False)
        if len(props) < 2 or not sha1s:
            return {}
        values = self.project.get_sha1_values(property_id=[p.id for p in props.values()], sha1=sha1s)
        by_sha1: dict[str, dict] = defaultdict(dict)
        for v in values:
            by_sha1[v.sha1][v.property_id] = v.value
        lat_id, lon_id = props['lat'].id, props['lon'].id
        positions = {}
        for sha1, row in by_sha1.items():
            position = valid_position(to_float(row.get(lat_id)), to_float(row.get(lon_id)))
            if position:
                positions[sha1] = position
        return positions

    def _save_positions(self, positions: dict[str, tuple[float, float]]) -> None:
        if not positions:
            return
        props = self._get_gps_properties(create=True)
        self.project.apply_commit(DataCommit(sha1_values=[
            Sha1Value(property_id=props[key].id, sha1=sha1, value=value)
            for sha1, (lat, lon) in positions.items() for key, value in (('lat', lat), ('lon', lon))
        ]))

    def _get_gps_properties(self, create: bool) -> dict[str, Property]:
        names = {'lat': LATITUDE_PROPERTY, 'lon': LONGITUDE_PROPERTY}
        with self._props_lock:
            existing = {p.name: p for p in self.project.get_properties()
                        if p.dtype == 'number' and p.mode == 'sha1'}
            props = {key: existing[name] for key, name in names.items() if name in existing}
            if create:
                group_id = self._get_group_id()
                for key, name in names.items():
                    if key not in props:
                        props[key] = self.project.add_property(
                            name, 'number', 'sha1', readonly=True, property_group_id=group_id)
            return props

    def _get_group_id(self) -> int | None:
        if not hasattr(self.project, 'add_property_group'):
            return None
        group = next((g for g in self.project.get_property_groups() if g.name == PROPERTY_GROUP), None)
        return (group or self.project.add_property_group(PROPERTY_GROUP)).id

    def _local_paths(self, sha1s: list[str]) -> dict[str, str]:
        """{sha1: path} of the first local file of each sha1; remote (IIIF) files have no EXIF to read."""
        local_sources = {s.id for s in self.project.get_file_sources() if s.dtype != 'iiif'}
        folders = {f.id: f.path for f in self.project.get_folders()
                   if f.path is not None and f.source_id in local_sources}
        paths = {}
        for f in self.project.get_files(sha1=sha1s):
            if f.name and f.folder_id in folders:
                paths.setdefault(f.sha1, f'{folders[f.folder_id]}/{f.name}')
        return paths

    def _get_instances(self, context: ActionContext):
        if context.instance_ids:
            return self.project.get_instances(id=context.instance_ids)
        return self.project.get_instances()

    def _get_sha1s(self, context: ActionContext) -> list[str]:
        return list(dict.fromkeys(i.sha1 for i in self._get_instances(context) if i.sha1))


class ExtractGpsTask(Task):
    def __init__(self, plugin: GeoPlugin, sha1s: list[str]):
        super().__init__()
        self.plugin = plugin
        self.sha1s = sha1s
        self.name = 'GPS'

    def start(self) -> None:
        self.state.total = len(self.sha1s)
        self._notify()
        for i in range(0, len(self.sha1s), BATCH_SIZE):
            if self.is_cancelled():
                break
            chunk = self.sha1s[i:i + BATCH_SIZE]
            try:
                positions = self.plugin.extract_and_save(chunk)
            except Exception as e:
                print(f'PanopticGeo: failed to read GPS positions: {e!r}')
                self.state.failed += len(chunk)
                self._notify()
                continue
            self.state.done += len(positions)
            self.state.failed += len(chunk) - len(positions)
            self._notify()


# --- EXIF ---------------------------------------------------------------------------------------

def read_exif_positions(paths: dict[str, str]) -> dict[str, tuple[float, float]]:
    def read(item):
        sha1, path = item
        try:
            position = exif_position(path)
        except Exception as e:
            print(f'PanopticGeo: cannot read EXIF of {path}: {e}')
            return None
        return (sha1, position) if position else None

    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        return dict(r for r in pool.map(read, paths.items()) if r is not None)


def exif_position(path: str) -> tuple[float, float] | None:
    with Image.open(path) as image:
        gps = image.getexif().get_ifd(GPS_IFD)
    if not gps or GPS_LATITUDE not in gps or GPS_LONGITUDE not in gps:
        return None
    lat = dms_to_degrees(gps[GPS_LATITUDE], gps.get(GPS_LATITUDE_REF, 'N'))
    lon = dms_to_degrees(gps[GPS_LONGITUDE], gps.get(GPS_LONGITUDE_REF, 'E'))
    # cameras without a fix often write 0/0
    if lat == 0 and lon == 0:
        return None
    return valid_position(lat, lon)


def dms_to_degrees(dms, ref) -> float:
    if isinstance(ref, bytes):
        ref = ref.decode(errors='ignore')
    d, m, s = (float(v) for v in (list(dms) + [0, 0])[:3])
    degrees = d + m / 60 + s / 3600
    return -degrees if str(ref).strip().upper() in ('S', 'W') else degrees


# --- Coordinates parsing ------------------------------------------------------------------------

_NUMBER = r'\d+(?:[.,]\d+)?'
_DMS_BODY = (rf'(?P<sign>[-+])?\s*(?P<d>{_NUMBER})\s*°\s*'
             rf'(?:(?P<m>{_NUMBER})\s*[\'′’]\s*)?(?:(?P<s>{_NUMBER})\s*(?:"|″|\'\'|”)\s*)?')
# hemisphere letter before (N 48°51') or after (48°51'N) each value; O is the French "ouest"
_DMS_PREFIX = re.compile(rf'(?P<h>[NSEWO])?\s*{_DMS_BODY}')
_DMS_SUFFIX = re.compile(rf'{_DMS_BODY}(?P<h>[NSEWO])?')
_WKT_POINT = re.compile(r'^\s*POINT\s*\(\s*(\S+)\s+(\S+)\s*\)\s*$', re.IGNORECASE)


def to_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip().replace(',', '.')) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def valid_position(lat, lon) -> tuple[float, float] | None:
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def parse_coordinates(text) -> tuple[float, float] | None:
    """(lat, lon) from a text: "48.8584, 2.2945", "48,8584 2,2945", 48°51'30"N 2°17'40"E or POINT(lon lat)."""
    if not isinstance(text, str) or not text.strip():
        return None
    wkt = _WKT_POINT.match(text)
    if wkt:
        return valid_position(to_float(wkt.group(2)), to_float(wkt.group(1)))
    if '°' in text:
        return _parse_dms(text)

    if '.' in text or ',' not in text:
        numbers = re.findall(r'[-+]?\d+(?:\.\d+)?', text)
    else:
        # decimal commas: the two numbers are separated by spaces or a semicolon
        numbers = [t.replace(',', '.') for t in re.split(r'[;\s]+', text.strip()) if t]
        if len(numbers) == 1 and text.count(',') == 1:
            numbers = text.split(',')
    if len(numbers) != 2:
        return None
    return valid_position(to_float(numbers[0]), to_float(numbers[1]))


def _parse_dms(text: str) -> tuple[float, float] | None:
    pattern = _DMS_PREFIX if re.match(r'\s*[NSEWO]', text) else _DMS_SUFFIX
    values = []
    for match in pattern.finditer(text):
        d, m, s = (to_float(match.group(k)) or 0 for k in ('d', 'm', 's'))
        degrees = d + m / 60 + s / 3600
        hemisphere = match.group('h') or ''
        if match.group('sign') == '-' or hemisphere in ('S', 'W', 'O'):
            degrees = -degrees
        values.append((hemisphere, degrees))
    if len(values) != 2:
        return None
    if values[0][0] in ('E', 'W', 'O') or values[1][0] in ('N', 'S'):
        values.reverse()
    return valid_position(values[0][1], values[1][1])


# --- Projection and layout ----------------------------------------------------------------------

def mercator(lat: float, lon: float) -> tuple[float, float]:
    lat = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    return math.radians(lon), math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def unwrap_longitudes(lons: list[float]) -> list[float]:
    """Shift the western longitudes by 360° when the points straddle the antimeridian."""
    shifted = [lon + 360 if lon < 0 else lon for lon in lons]
    if max(shifted) - min(shifted) < max(lons) - min(lons):
        return shifted
    return lons


def layout(positions: dict[str, tuple[float, float]], spread_duplicates: bool = True,
           spacing: float = 1.0) -> dict[str, tuple[float, float]]:
    """Map positions of geographic points: Web Mercator, centered and scaled to fit the map disc,
    with the same scale on both axes so that the geography is not distorted."""
    sha1s = sorted(positions)
    lons = unwrap_longitudes([positions[s][1] for s in sha1s])
    projected = [mercator(positions[s][0], lon) for s, lon in zip(sha1s, lons)]
    xs, ys = [p[0] for p in projected], [p[1] for p in projected]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    max_dist = max(math.hypot(x - cx, y - cy) for x, y in projected)
    scale = MAP_RADIUS / max_dist if max_dist > 0 else 1.0
    points = {s: ((x - cx) * scale, (y - cy) * scale) for s, (x, y) in zip(sha1s, projected)}
    if spread_duplicates:
        spread(points, [positions[s] for s in sha1s], sha1s, spacing)
    return points


def spread(points: dict, positions: list[tuple[float, float]], sha1s: list[str], spacing: float) -> None:
    """Lay out the points sharing a position on a sunflower spiral centered on it."""
    same_place: dict[tuple, list[str]] = defaultdict(list)
    for sha1, (lat, lon) in zip(sha1s, positions):
        same_place[(round(lat, 6), round(lon, 6))].append(sha1)
    for group in same_place.values():
        if len(group) < 2:
            continue
        cx, cy = points[group[0]]
        for k, sha1 in enumerate(group):
            r = spacing * math.sqrt(k)
            angle = k * GOLDEN_ANGLE
            points[sha1] = (cx + r * math.cos(angle), cy + r * math.sin(angle))
