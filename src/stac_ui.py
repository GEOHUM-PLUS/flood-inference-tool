import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from threading import Thread
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import io
import urllib.request

import numpy as np
from PIL import Image, ImageTk
from tkintermapview import TkinterMapView
from tkintermapview.utility_functions import decimal_to_osm

from src.stac import (
    search_sentinel_2, download_sentinel_2_window,
    search_sentinel_2_l1c, download_sentinel_2_l1c_window,
    search_sentinel_1, download_sentinel_1_window,
    search_sentinel_1_grd, download_sentinel_1_grd_window,
    georeference_sentinel_1_grd_preview, render_sentinel_1_rtc_preview,
    render_sentinel_2_preview,
    group_items_by_date,
)

DEFAULT_MAP_POSITION = (47.803, 13.035)
DEFAULT_MAP_ZOOM = 5
DEFAULT_SEARCH_WINDOW_DAYS = 30
PREVIEW_ASSET_KEYS = ['rendered_preview', 'thumbnail', 'visual']
# a date can have many same-date scenes (adjacent tiles/orbits); fetching their
# preview thumbnails in parallel instead of one at a time keeps selecting a busy
# date from taking tens of seconds
PREVIEW_FETCH_WORKERS = 8

STAC_DATA_TYPES = {
    'sentinel-2': {
        'title': 'Sentinel-2',
        'show_cloud_cover': True,
        'default_level': 'L2A',
        'levels': {
            # recent items of either level have no small preview image, so it's
            # rendered from a coarse overview of the true-colour 'visual' asset
            'L2A': {'search': search_sentinel_2, 'download': download_sentinel_2_window,
                    'render_preview': render_sentinel_2_preview},
            'L1C': {'search': search_sentinel_2_l1c, 'download': download_sentinel_2_l1c_window,
                    'render_preview': render_sentinel_2_preview},
        },
    },
    'sentinel-1': {
        'title': 'Sentinel-1',
        'show_cloud_cover': False,
        # ascending/descending passes view the ground from different geometries
        # (look direction, incidence angle), so a date with both shouldn't be
        # mosaicked into a single scene -- list them as separate rows instead.
        'split_by_orbit': True,
        # GRD here is calibrated by this tool but not terrain-corrected, unlike
        # RTC -- see MANUAL.md. Still the default: some users get better results
        # from it than from RTC despite that, depending on the scene.
        'default_level': 'GRD',
        'levels': {
            # GRD's quick-look 'thumbnail' is in raw acquisition geometry, not
            # north-up, so it's warped with the scene's GCPs before being drawn.
            # Only that asset is used: some (older) GRD items also have a
            # server-rendered 'rendered_preview' that is already north-up, and
            # warping that one again would mirror and misplace it.
            'GRD': {'search': search_sentinel_1_grd, 'download': download_sentinel_1_grd_window,
                    'preview_asset_keys': ['thumbnail'],
                    'georeference_preview': georeference_sentinel_1_grd_preview},
            # most RTC items have no preview asset at all, so the preview is
            # rendered from the data's own overviews instead, styled like GRD's
            'RTC': {'search': search_sentinel_1, 'download': download_sentinel_1_window,
                    'render_preview': render_sentinel_1_rtc_preview},
        },
    },
}

def open_stac_search_window(parent, on_download, data_type='sentinel-2'):
    '''Opens a window to search Sentinel-1/Sentinel-2 scenes (from Planetary Computer,
    or earth-search for Sentinel-2 L1C) by drawing a bounding box on a map, then download
    only that bbox's window of the required bands for a chosen date and processing level
    (mosaicking together all scenes found on that date, if more than one covers the area).
    on_download(output_path) is called once a download finishes.'''
    StacSearchWindow(parent, on_download, data_type)

class CanvasImageOverlay:
    '''A simple axis-aligned image overlay for TkinterMapView, positioned to a bbox
    (min_lon, min_lat, max_lon, max_lat). Registers itself in the map widget's own
    canvas_polygon_list so it gets repositioned automatically on pan/zoom, the same
    way the library's built-in polygons/paths do (it just calls .draw(move=...) on
    everything in that list, with no type check).'''

    def __init__(self, map_widget, bbox, pil_image):
        self.map_widget = map_widget
        self.bbox = bbox
        self.pil_image = pil_image
        self.photo_image = None
        self.canvas_image_id = None
        self.last_render_key = None
        self.deleted = False

        map_widget.canvas_polygon_list.append(self)
        self.draw()

    def canvas_pos(self, lat, lon, widget_tile_width, widget_tile_height):
        tile_position = decimal_to_osm(lat, lon, round(self.map_widget.zoom))
        x = ((tile_position[0] - self.map_widget.upper_left_tile_pos[0]) / widget_tile_width) * self.map_widget.width
        y = ((tile_position[1] - self.map_widget.upper_left_tile_pos[1]) / widget_tile_height) * self.map_widget.height
        return x, y

    def draw(self, move=False):
        if self.deleted:
            return

        min_lon, min_lat, max_lon, max_lat = self.bbox
        widget_tile_width = self.map_widget.lower_right_tile_pos[0] - self.map_widget.upper_left_tile_pos[0]
        widget_tile_height = self.map_widget.lower_right_tile_pos[1] - self.map_widget.upper_left_tile_pos[1]

        x0, y0 = self.canvas_pos(max_lat, min_lon, widget_tile_width, widget_tile_height)
        x1, y1 = self.canvas_pos(min_lat, max_lon, widget_tile_width, widget_tile_height)

        # only render the part of the image inside the viewport: when zoomed in far, the
        # full on-screen size can be enormous (gigapixels) and exhaust memory
        vis_x0, vis_y0 = max(x0, 0), max(y0, 0)
        vis_x1, vis_y1 = min(x1, self.map_widget.width), min(y1, self.map_widget.height)
        dest_size = (round(vis_x1 - vis_x0), round(vis_y1 - vis_y0))

        if dest_size[0] < 1 or dest_size[1] < 1 or x1 <= x0 or y1 <= y0:
            self.hide()
            return

        img_w, img_h = self.pil_image.size
        crop_box = (
            (vis_x0 - x0) / (x1 - x0) * img_w, (vis_y0 - y0) / (y1 - y0) * img_h,
            (vis_x1 - x0) / (x1 - x0) * img_w, (vis_y1 - y0) / (y1 - y0) * img_h,
        )

        render_key = (dest_size, crop_box)
        if render_key != self.last_render_key:
            self.photo_image = ImageTk.PhotoImage(self.pil_image.resize(dest_size, Image.Resampling.BILINEAR, box=crop_box))
            self.last_render_key = render_key
            if self.canvas_image_id is not None:
                self.map_widget.canvas.delete(self.canvas_image_id)
                self.canvas_image_id = None

        if self.canvas_image_id is None:
            self.canvas_image_id = self.map_widget.canvas.create_image(vis_x0, vis_y0, image=self.photo_image, anchor='nw', tags='thumbnail_preview')
        else:
            self.map_widget.canvas.coords(self.canvas_image_id, vis_x0, vis_y0)

        self.map_widget.manage_z_order()

    def hide(self):
        if self.canvas_image_id is not None:
            self.map_widget.canvas.delete(self.canvas_image_id)
            self.canvas_image_id = None
        self.last_render_key = None

    def delete(self):
        if self.canvas_image_id is not None:
            self.map_widget.canvas.delete(self.canvas_image_id)
            self.canvas_image_id = None
        if self in self.map_widget.canvas_polygon_list:
            self.map_widget.canvas_polygon_list.remove(self)
        self.deleted = True

class StacSearchWindow:
    def __init__(self, parent, on_download, data_type='sentinel-2'):
        self.on_download = on_download
        self.type_config = STAC_DATA_TYPES[data_type]
        self.bbox = None
        self.groups = []  # list of (date, items) tuples, one per result row
        self.drawing = False
        self.draw_start = None
        self.draw_rectangle_id = None
        self.bbox_polygon = None
        self.preview_overlays = []
        self.preview_request_id = 0

        self.window = tk.Toplevel(parent)
        self.window.title(f'Search {self.type_config["title"]} (STAC)')

        self.map_widget = TkinterMapView(self.window, width=760, height=480, corner_radius=0)
        # the default OpenStreetMap tile server started returning 403 (access blocked);
        # Esri's World Street Map is free to use and needs no API key
        self.map_widget.set_tile_server('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}', max_zoom=19)
        self.map_widget.set_position(*DEFAULT_MAP_POSITION)
        self.map_widget.set_zoom(DEFAULT_MAP_ZOOM)
        self.map_widget.pack(fill=tk.BOTH, expand=True)

        controls = tk.Frame(self.window)
        controls.pack(fill=tk.X, padx=5, pady=5)

        self.draw_button = tk.Button(controls, text='Draw bounding box', command=self.toggle_draw_mode)
        self.draw_button.grid(row=0, column=0, padx=(0, 10))

        self.bbox_label = tk.Label(controls, text='Bounding box: none selected')
        self.bbox_label.grid(row=0, column=1, columnspan=3, sticky='w')

        tk.Label(controls, text='Level:').grid(row=0, column=4, sticky='e')
        level_names = list(self.type_config['levels'].keys())
        self.level_var = tk.StringVar(self.window, value=self.type_config['default_level'])
        tk.OptionMenu(controls, self.level_var, *level_names, command=lambda _: self.on_level_changed()).grid(row=0, column=5, sticky='w')

        tk.Label(controls, text='From:').grid(row=1, column=0, sticky='e')
        date_end = datetime.date.today()
        date_start = date_end - datetime.timedelta(days=DEFAULT_SEARCH_WINDOW_DAYS)
        self.date_start_var = tk.StringVar(self.window, value=date_start.isoformat())
        tk.Entry(controls, width=12, textvariable=self.date_start_var).grid(row=1, column=1)

        tk.Label(controls, text='To:').grid(row=1, column=2, sticky='e')
        self.date_end_var = tk.StringVar(self.window, value=date_end.isoformat())
        tk.Entry(controls, width=12, textvariable=self.date_end_var).grid(row=1, column=3)

        self.cloud_cover_var = tk.StringVar(self.window, value='90')
        if self.type_config['show_cloud_cover']:
            tk.Label(controls, text='Max cloud cover (%):').grid(row=1, column=4, sticky='e')
            tk.Entry(controls, width=6, textvariable=self.cloud_cover_var).grid(row=1, column=5)

        self.search_button = tk.Button(controls, text='Search', command=self.search)
        self.search_button.grid(row=1, column=6, padx=(10, 0))

        results_frame = tk.Frame(self.window)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))

        scrollbar = tk.Scrollbar(results_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_listbox = tk.Listbox(results_frame, height=8, yscrollcommand=scrollbar.set, font=('Courier', 10))
        self.results_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.results_listbox.yview)
        self.results_listbox.bind('<<ListboxSelect>>', self.on_result_selected)

        self.download_button = tk.Button(self.window, text='Download Selected', command=self.download_selected)
        self.download_button.pack(pady=(0, 5))

        self.download_progressbar = ttk.Progressbar(self.window, length=500, maximum=100)
        self.download_progressbar.pack(pady=(0, 5))

    def toggle_draw_mode(self):
        if not self.drawing:
            self.drawing = True
            self.draw_button.config(text='Click and drag on the map...')
            self.map_widget.canvas.bind('<Button-1>', self.on_draw_start)
            self.map_widget.canvas.bind('<B1-Motion>', self.on_draw_drag)
            self.map_widget.canvas.bind('<ButtonRelease-1>', self.on_draw_end)
        else:
            self.stop_drawing()

    def stop_drawing(self):
        self.drawing = False
        self.draw_start = None
        self.draw_button.config(text='Draw bounding box')
        self.map_widget.canvas.bind('<Button-1>', self.map_widget.mouse_click)
        self.map_widget.canvas.bind('<B1-Motion>', self.map_widget.mouse_move)
        self.map_widget.canvas.bind('<ButtonRelease-1>', self.map_widget.mouse_release)

    def on_draw_start(self, event):
        self.draw_start = (event.x, event.y)
        if self.draw_rectangle_id is not None:
            self.map_widget.canvas.delete(self.draw_rectangle_id)
            self.draw_rectangle_id = None

    def on_draw_drag(self, event):
        if self.draw_start is None:
            return
        if self.draw_rectangle_id is not None:
            self.map_widget.canvas.delete(self.draw_rectangle_id)
        x0, y0 = self.draw_start
        self.draw_rectangle_id = self.map_widget.canvas.create_rectangle(x0, y0, event.x, event.y, outline='red', width=2)

    def on_draw_end(self, event):
        if self.draw_start is None:
            self.stop_drawing()
            return
        x0, y0 = self.draw_start
        x1, y1 = event.x, event.y

        if self.draw_rectangle_id is not None:
            self.map_widget.canvas.delete(self.draw_rectangle_id)
            self.draw_rectangle_id = None

        lat0, lon0 = self.map_widget.convert_canvas_coords_to_decimal_coords(x0, y0)
        lat1, lon1 = self.map_widget.convert_canvas_coords_to_decimal_coords(x1, y1)

        min_lon, max_lon = sorted([lon0, lon1])
        min_lat, max_lat = sorted([lat0, lat1])
        self.bbox = (min_lon, min_lat, max_lon, max_lat)

        if self.bbox_polygon is not None:
            self.bbox_polygon.delete()
        self.bbox_polygon = self.map_widget.set_polygon(
            [(max_lat, min_lon), (max_lat, max_lon), (min_lat, max_lon), (min_lat, min_lon)],
            outline_color='red', fill_color=None, border_width=3
        )

        self.bbox_label.config(text=f'Bounding box: {min_lon:.4f}, {min_lat:.4f}, {max_lon:.4f}, {max_lat:.4f}')
        self.stop_drawing()

    def on_level_changed(self):
        # a previous search's results are from the level we just switched away
        # from (a different STAC collection/provider), so they no longer apply
        self.groups = []
        self.results_listbox.delete(0, tk.END)
        self.clear_preview()

    def search(self):
        if self.bbox is None:
            messagebox.showerror('Error', 'Please draw a bounding box on the map first.')
            return

        search_kwargs = {}
        if self.type_config['show_cloud_cover']:
            try:
                search_kwargs['max_cloud_cover'] = float(self.cloud_cover_var.get())
            except ValueError:
                messagebox.showerror('Error', 'Max cloud cover must be a number.')
                return

        date_start = self.date_start_var.get()
        date_end = self.date_end_var.get()
        bbox = self.bbox
        search_fn = self.type_config['levels'][self.level_var.get()]['search']

        self.search_button.config(state='disabled', text='Searching...')
        self.results_listbox.delete(0, tk.END)
        self.clear_preview()

        def run_search():
            try:
                items = search_fn(bbox, date_start, date_end, **search_kwargs)
            except Exception as exc:
                self.window.after(0, lambda exc=exc: self.search_failed(exc))
                return
            self.window.after(0, lambda: self.search_done(items))

        Thread(target=run_search, daemon=True).start()

    def search_failed(self, exc):
        # the search window may have been closed while the background search was running
        if not self.window.winfo_exists():
            return
        self.search_button.config(state='normal', text='Search')
        messagebox.showerror('Search failed', str(exc))

    def search_done(self, items):
        if not self.window.winfo_exists():
            return
        self.groups = group_items_by_date(items, split_by_orbit=self.type_config.get('split_by_orbit', False))
        self.search_button.config(state='normal', text='Search')
        for date, group_items in self.groups:
            self.results_listbox.insert(tk.END, self.format_group_line(date, group_items))
        if not items:
            messagebox.showinfo('No results', f'No {self.type_config["title"]} scenes found for this area and date range.')

    def format_group_line(self, date, group_items):
        date_text = date.strftime('%Y-%m-%d')
        scene_text = '1 scene ' if len(group_items)==1 else f'{len(group_items)} scenes'
        if self.type_config['show_cloud_cover']:
            cloud_cover = np.mean([item.properties.get('eo:cloud_cover', float('nan')) for item in group_items])
            return f'{date_text}  |  {scene_text}  |  mean cloud cover: {cloud_cover:5.1f}%'
        orbits = sorted({item.properties.get('sat:orbit_state', '?') for item in group_items})
        return f'{date_text}  |  {scene_text}  |  orbit: {", ".join(orbits):10s}'

    def on_result_selected(self, event):
        selection = self.results_listbox.curselection()
        if not selection:
            return
        date, group_items = self.groups[selection[0]]
        self.clear_preview()
        self.preview_request_id += 1
        level_config = self.type_config['levels'][self.level_var.get()]
        asset_keys = level_config.get('preview_asset_keys', PREVIEW_ASSET_KEYS)
        georeference = level_config.get('georeference_preview')
        render = level_config.get('render_preview')
        Thread(target=self.fetch_previews, args=(group_items, self.preview_request_id, asset_keys, georeference, render), daemon=True).start()

    def fetch_previews(self, group_items, request_id, asset_keys=PREVIEW_ASSET_KEYS, georeference=None, render=None):
        '''
        Fetches every scene's preview thumbnail in the selected date's group in
        parallel (a date can have many same-date scenes from adjacent tiles/orbits,
        and fetching them one at a time can take tens of seconds), adding each
        overlay to the map as soon as it arrives rather than waiting for all of them.
        asset_keys: the item asset keys to try as preview, in order of preference.
        georeference(item, pil_image) -> (bbox, pil_image), if given, turns a
        thumbnail that isn't a north-up image of item.bbox into one.
        render(item) -> (bbox, pil_image), if given, is used instead of any
        preview asset, building the preview from the item's data directly.
        '''
        with ThreadPoolExecutor(max_workers=min(PREVIEW_FETCH_WORKERS, len(group_items))) as executor:
            futures = [executor.submit(self.fetch_one_preview, item, asset_keys, georeference, render) for item in group_items]
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    bbox, pil_image = result
                    self.window.after(0, lambda bbox=bbox, pil_image=pil_image, request_id=request_id: self.add_preview_overlay(bbox, pil_image, request_id))

    def fetch_one_preview(self, item, asset_keys=PREVIEW_ASSET_KEYS, georeference=None, render=None):
        if render is not None:
            try:
                return render(item)
            except Exception:
                return None
        preview_href = next((item.assets[key].href for key in asset_keys if key in item.assets), None)
        if preview_href is None:
            return None
        # earth-search (used for Sentinel-2 L1C) gives s3:// asset hrefs, which
        # urlopen can't fetch directly; roda.sentinel-hub.com is a public https
        # mirror of the same Sinergise buckets, keyed the same way.
        if preview_href.startswith('s3://'):
            preview_href = 'https://roda.sentinel-hub.com/' + preview_href[len('s3://'):]
        try:
            with urllib.request.urlopen(preview_href) as response:
                image_bytes = response.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGBA')
            if georeference is not None:
                return georeference(item, pil_image)
            return item.bbox, pil_image
        except Exception:
            return None

    def add_preview_overlay(self, bbox, pil_image, request_id):
        # ignore results from a stale request (the user selected another row since, or
        # the search window may have been closed while the background fetch was running)
        if not self.window.winfo_exists() or request_id!=self.preview_request_id:
            return
        self.preview_overlays.append(CanvasImageOverlay(self.map_widget, bbox, pil_image))

    def clear_preview(self):
        for overlay in self.preview_overlays:
            overlay.delete()
        self.preview_overlays = []

    def download_selected(self):
        selection = self.results_listbox.curselection()
        if not selection:
            messagebox.showerror('Error', 'Please select a scene from the results list first.')
            return
        date, group_items = self.groups[selection[0]]

        output_path = filedialog.asksaveasfilename(defaultextension='.tif', filetypes=[('TIF', '*.tif')])
        if not output_path:
            return

        bbox = self.bbox
        download_fn = self.type_config['levels'][self.level_var.get()]['download']
        self.download_button.config(state='disabled', text='Downloading...')
        self.download_progressbar['value'] = 0

        def report_progress(done, total):
            self.window.after(0, lambda done=done, total=total: self.update_download_progress(done, total))

        def run_download():
            try:
                download_fn(group_items, bbox, output_path, progress_callback=report_progress)
            except Exception as exc:
                self.window.after(0, lambda exc=exc: self.download_failed(exc))
                return
            self.window.after(0, lambda: self.download_done(output_path))

        Thread(target=run_download, daemon=True).start()

    def update_download_progress(self, done, total):
        # the search window may have been closed while the background download was running
        if not self.window.winfo_exists():
            return
        self.download_progressbar['value'] = 100 * done / total

    def download_failed(self, exc):
        if not self.window.winfo_exists():
            return
        self.download_button.config(state='normal', text='Download Selected')
        self.download_progressbar['value'] = 0
        messagebox.showerror('Download failed', str(exc))

    def download_done(self, output_path):
        # the search window may have been closed while the background download was running;
        # the download itself still succeeded, so the result is still handed back
        if self.window.winfo_exists():
            self.download_button.config(state='normal', text='Download Selected')
        self.on_download(output_path)
        messagebox.showinfo('Download complete', f'Saved to:\n{output_path}')
        if self.window.winfo_exists():
            self.window.destroy()
