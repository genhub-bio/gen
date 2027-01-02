use ratatui::style::Color;

use crate::theme::current_theme;

/// The cell size in logical pixels of the default config, which lengths given in pixels are
/// converted to cells with.
pub(crate) const LOGICAL_CELL_WIDTH: usize = 10;
pub(crate) const LOGICAL_CELL_HEIGHT: usize = 22;
/// The bundled font's advance, as a fraction of its size.
const FONT_ADVANCE: f32 = 0.6;

/// Pixel cell dimensions, scale and colors used by the pixel overlay, both when it is shown
/// through terminal graphics and when it is written into a PNG. Sizes are in pixels of the
/// rendered image. [`Self::with_scale`] derives a sharper config from a logical one: the same
/// grid of cells with every length multiplied, so a browser can show the image at its logical
/// size and use the extra pixels on high-density screens.
#[derive(Clone, Copy, Debug)]
pub struct RasterConfig {
    pub cell_width: usize,
    pub cell_height: usize,
    /// How many image pixels draw one logical pixel. Strokes, paddings and offsets that are a
    /// fixed number of logical pixels are multiplied by it.
    pub scale: usize,
    /// Used for cells whose foreground is `Color::Reset`.
    pub foreground: [u8; 3],
    /// Used for cells whose background is `Color::Reset`, and to fill the canvas.
    pub background: [u8; 3],
}

impl Default for RasterConfig {
    /// A 10x22 pixel cell, the proportions of the bundled font (0.6em advance, 1.32em line height),
    /// with the current theme's text and canvas colors.
    fn default() -> Self {
        let theme = current_theme();
        Self {
            cell_width: LOGICAL_CELL_WIDTH,
            cell_height: LOGICAL_CELL_HEIGHT,
            scale: 1,
            foreground: color_to_rgb(theme[0x05], [255; 3]),
            background: color_to_rgb(theme[0x00], [0; 3]),
        }
    }
}

impl RasterConfig {
    /// This config drawn at `scale` image pixels per logical pixel, so a scale of 2 writes an
    /// image twice as wide and tall with the same cell grid. A scale of 0 is treated as 1.
    /// The PNG declares 96 dpi times the scale, so 2 is 192 dpi and 3 is 288 dpi, close to a
    /// 300 dpi print.
    pub fn with_scale(self, scale: usize) -> Self {
        let scale = scale.max(1);
        let (cell_width, cell_height) = self.logical_cell_size();
        Self {
            cell_width: cell_width * scale,
            cell_height: cell_height * scale,
            scale,
            ..self
        }
    }

    /// This config with cells that hold text of `font_size` logical pixels, drawn at `scale`
    /// image pixels per logical pixel. The height follows from the rounded width, because the
    /// font fits a cell of these proportions exactly and any slack would show as gaps between
    /// adjacent box drawing characters. A cell is a whole number of image pixels but not always
    /// of logical ones: at scale 2 it can be 17.5 logical pixels tall.
    pub fn with_font_size(self, font_size: f32, scale: usize) -> Self {
        let scale = scale.max(1);
        let cell_width = (font_size * FONT_ADVANCE * scale as f32).round().max(1.0) as usize;
        Self {
            cell_width,
            cell_height: cell_width * LOGICAL_CELL_HEIGHT / LOGICAL_CELL_WIDTH,
            scale,
            ..self
        }
    }

    /// The cell size in logical pixels, which does not change with the scale. A viewer maps
    /// pointer positions to cells with it.
    pub fn logical_cell_size(&self) -> (usize, usize) {
        let scale = self.scale.max(1);
        (self.cell_width / scale, self.cell_height / scale)
    }
}

/// The RGB value a terminal color is drawn with, or `default` for `Color::Reset` and colors
/// the exporter has no value for.
pub fn color_to_rgb(color: Color, default: [u8; 3]) -> [u8; 3] {
    match color {
        Color::Reset => default,
        Color::Black => [0, 0, 0],
        Color::Red => [205, 49, 49],
        Color::Green => [13, 188, 121],
        Color::Yellow => [229, 229, 16],
        Color::Blue => [36, 114, 200],
        Color::Magenta => [188, 63, 188],
        Color::Cyan => [17, 168, 205],
        Color::Gray => [229, 229, 229],
        Color::DarkGray => [102, 102, 102],
        Color::LightRed => [241, 76, 76],
        Color::LightGreen => [35, 209, 139],
        Color::LightYellow => [245, 245, 67],
        Color::LightBlue => [59, 142, 234],
        Color::LightMagenta => [214, 112, 214],
        Color::LightCyan => [41, 184, 219],
        Color::White => [255, 255, 255],
        Color::Rgb(red, green, blue) => [red, green, blue],
        Color::Indexed(_) => default,
    }
}

#[cfg(test)]
mod tests {
    use crate::raster_config::RasterConfig;

    #[test]
    fn test_with_font_size_keeps_the_proportions_of_the_font() {
        for (font_size, cell) in [(8.0, (10, 22)), (13.0, (16, 35)), (24.0, (29, 63))] {
            let config = RasterConfig::default().with_font_size(font_size, 2);

            assert_eq!((config.cell_width, config.cell_height), cell);
            assert_eq!(config.scale, 2);
        }
    }
}
