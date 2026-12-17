# Panoptic Geo 🌍

Plugin that places images on a geographic map in Panoptic's spatial view, from GPS coordinates.

## Usage

It adds two functions:

- **geo_map** (map view): creates a spatial view where each image sits at its geographic position, north up. The coordinates come from one of these sources:
  - **Latitude + longitude properties**: two number properties, in decimal degrees.
  - **One "lat, lon" text property**: e.g. `48.8584, 2.2945`, `48,8584 2,2945`, `48°51'30"N 2°17'40"E`, `N 48°51'30" E 2°17'40"` or `POINT(2.2945 48.8584)` (WKT, longitude first).
  - **GPS of the files (EXIF)**: reads the GPS position stored by the camera in the original files (local files only), and saves it in the `gps_latitude` / `gps_longitude` properties of a `Geo` property group, so the files are read only once.

  Properties can be per image (sha1), per instance or per file. Images without valid coordinates are left out of the map, with a warning giving their count.

  Images taken at the very same place are laid out on a small spiral around it (`spread_duplicates`, `duplicate_spacing`) instead of being stacked.

- **extract_gps** (execute button): reads the EXIF GPS position of the selected images in a background task and stores it in the `gps_latitude` / `gps_longitude` properties, to filter or sort by position, or to export it.

## Projection

Positions are projected with Web Mercator (the projection of OpenStreetMap and most web maps), then centered and scaled with the same factor on both axes to fit the map (radius 100), so shapes and relative distances are kept. Points on both sides of the antimeridian (e.g. Fiji and Samoa) are kept together.

The spatial view only draws images: there is no basemap behind them.

## Tests

```
PYTHONPATH=<Panoptic>/panoptic_back:<parent folder of PanopticGeo> python -m pytest tests
```
