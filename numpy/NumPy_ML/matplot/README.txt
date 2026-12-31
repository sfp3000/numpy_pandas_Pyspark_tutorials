MATPLOTLIB COURSE: PLOTTING IN PYTHON, 120 LESSONS IN 12 NOTEBOOKS
===================================================================
Folder: C:\saad\claude\matplot

WHAT THIS IS
  A complete course in making charts with matplotlib, the library that pandas plotting, seaborn and most other
  Python plotting tools are built on. It starts with a single line plot and ends with dashboards, animations,
  scientific figures and a one-page PDF report. Ten lessons per notebook, numbered 1-120 across the course.

  Every lesson has:
    - a plain-language explanation of one idea (technical words are explained the first time they appear),
    - one complete, runnable example that makes the chart,
    - "What to notice": what to look at in the result (checked against the actual output),
    - two exercises, each with an empty cell for your answer and a hidden "Show a possible answer".
  Level 1 = first steps ... Level 5 = advanced. All data is made up inside the notebooks; nothing is downloaded.
  The notebooks have been run once, so the charts are visible without running anything.

HOW TO USE
  Open a notebook in Jupyter and run the cells in order (Shift+Enter), or use Run All. Each notebook runs in
  under 30 seconds (about 2.5 minutes for all 12). Later parts use what earlier parts taught, and lessons name
  the earlier lessons they build on.

  Some lessons write files (PNG, SVG, PDF, GIF, a style file, PDF reports) into a folder plot_output next to
  the notebooks. Open them to see the exported results; delete the folder any time, the notebooks recreate it.

THE NOTEBOOKS AND LESSONS  ([L1]-[L5] = level)
  01_intro_first_plots.ipynb  (Your First Plots)
       1  [L1]  Your first plot
       2  [L1]  Figure and Axes, the object-oriented way
       3  [L1]  Plotting mathematical functions with NumPy
       4  [L1]  Several lines and a legend
       5  [L1]  Titles, labels and units
       6  [L1]  Colors
       7  [L1]  Line styles, widths and markers
       8  [L1]  Axis limits and the grid
       9  [L2]  Figure size and resolution
      10  [L2]  Saving a figure to a file

  02_basic_chart_types.ipynb  (The Basic Chart Types)
      11  [L1]  Scatter plots
      12  [L2]  Bubble charts: color and size carry more data
      13  [L1]  Bar charts
      14  [L1]  Horizontal and sorted bars
      15  [L2]  Grouped bars
      16  [L2]  Stacked bars
      17  [L1]  Histograms
      18  [L1]  Pie and donut charts
      19  [L2]  Box plots
      20  [L2]  Area charts

  03_styling_and_text.ipynb  (Styling, Text and Annotations)
      21  [L1]  Style sheets
      22  [L2]  Changing the defaults with rcParams
      23  [L1]  Text properties: fonts, weight, color, rotation
      24  [L2]  Annotations with arrows
      25  [L2]  Placing text relative to the Axes, and text boxes
      26  [L2]  Spines: the frame around the plot
      27  [L3]  Legends in depth
      28  [L2]  Reference lines and highlighted regions
      29  [L2]  Transparency and drawing order
      30  [L3]  A clean, publication-ready look

  04_layouts_and_subplots.ipynb  (Layouts and Subplots)
      31  [L1]  A grid of subplots
      32  [L2]  Sharing axes
      33  [L2]  Spacing: tight_layout and constrained layout
      34  [L3]  Panels of different sizes with GridSpec
      35  [L3]  Named layouts with subplot_mosaic
      36  [L2]  Two y axes with twinx
      37  [L3]  Insets: a zoomed view inside a plot
      38  [L2]  Figure-wide titles, labels and one shared legend
      39  [L3]  Placing Axes by hand, and subfigures
      40  [L3]  Small multiples

  05_axes_scales_ticks_dates.ipynb  (Axes, Scales, Ticks and Dates)
      41  [L2]  Logarithmic scales
      42  [L3]  Symmetric log and other scales
      43  [L3]  Where the ticks go: locators
      44  [L3]  How the ticks are written: formatters
      45  [L2]  Dates on the x axis
      46  [L3]  Custom date ticks
      47  [L2]  Categorical axes and strip plots
      48  [L2]  Inverted axes and aspect ratio
      49  [L3]  Secondary axes for unit conversions
      50  [L2]  Step plots and gaps in data

  06_statistical_plots.ipynb  (Statistical Plots)
      51  [L2]  Error bars
      52  [L3]  Confidence bands for curves
      53  [L2]  Violin plots
      54  [L3]  2-D histograms and hexbin for many points
      55  [L3]  Smooth density curves (KDE)
      56  [L3]  Cumulative distributions (ECDF)
      57  [L3]  Regression lines and residuals
      58  [L3]  Scatter-plot matrix (pairs plot)
      59  [L4]  Q-Q plots: is my data normal?
      60  [L4]  A complete distribution comparison

  07_color_images_and_contours.ipynb  (Color, Images and Contours)
      61  [L2]  Colormaps and their families
      62  [L2]  Colorbars in detail
      63  [L2]  Images from arrays with imshow
      64  [L3]  Annotated heatmaps
      65  [L3]  Grids of values: meshgrid and pcolormesh
      66  [L2]  Contour plots
      67  [L4]  Color normalization: log, power and centered scales
      68  [L4]  Discrete colors: BoundaryNorm and ListedColormap
      69  [L3]  Making your own colormap
      70  [L3]  Colors everyone can read

  08_3d_polar_and_fields.ipynb  (3D, Polar and Vector Fields)
      71  [L2]  3-D lines and scatter plots
      72  [L3]  Surfaces and viewing angles
      73  [L3]  Wireframes and contours in 3-D
      74  [L3]  3-D bar charts
      75  [L2]  Polar plots
      76  [L3]  Polar bar charts and wind roses
      77  [L3]  Radar (spider) charts
      78  [L3]  Vector fields with quiver
      79  [L3]  Streamlines
      80  [L4]  Scattered data: triangulation

  09_special_and_storytelling_charts.ipynb  (Special and Storytelling Charts)
      81  [L2]  Lollipop charts and dot plots
      82  [L3]  Dumbbell charts (before and after)
      83  [L3]  Slope charts
      84  [L3]  Bump charts (rankings over time)
      85  [L3]  Waterfall charts
      86  [L3]  Gantt charts (project timelines)
      87  [L4]  Calendar heatmaps
      88  [L3]  Waffle charts
      89  [L3]  Population pyramids
      90  [L3]  Timelines

  10_plotting_with_pandas.ipynb  (Plotting with pandas)
      91  [L1]  DataFrame.plot: a line chart in one line
      92  [L1]  Bar charts from a DataFrame
      93  [L2]  Histograms and box plots from a DataFrame
      94  [L2]  Scatter and hexbin from a DataFrame
      95  [L2]  Time series: resampling
      96  [L3]  Rolling averages and bands
      97  [L2]  One panel per column: subplots=True
      98  [L3]  Grouping, pivoting and plotting
      99  [L3]  Finishing a pandas chart with matplotlib
     100  [L3]  Scatter matrix and correlation heatmap from pandas

  11_animation_and_saving.ipynb  (Animation, Exporting and Reusable Code)
     101  [L3]  Your first animation
     102  [L3]  A curve that draws itself
     103  [L4]  Animating many points
     104  [L4]  A bar chart race
     105  [L3]  Saving animations as GIF (and MP4)
     106  [L3]  Exporting for print and papers
     107  [L3]  Multi-page PDF reports
     108  [L4]  Images inside charts
     109  [L3]  Your own style file
     110  [L4]  Reusable plotting functions

  12_projects.ipynb  (Projects)
     111  [L4]  Project: a stock chart with candlesticks and volume
     112  [L4]  Project: a weather dashboard
     113  [L4]  Project: a machine-learning training report
     114  [L4]  Project: a sales dashboard with KPI cards and sparklines
     115  [L5]  Project: a figure for a scientific paper
     116  [L4]  Project: when are people active? An hour × weekday heatmap
     117  [L4]  Project: survey results as a diverging bar chart
     118  [L5]  Project: a ridgeline chart
     119  [L5]  Project: an annotated story chart
     120  [L5]  Final project: a one-page report saved as PDF

REQUIREMENTS (all already in C:\Python311, the Jupyter Python)
  matplotlib 3.9 and numpy (all parts), pandas (part 10), Pillow for GIF files (part 11).

  Notes about this computer:
  - seaborn is installed (0.12) but does not work with the installed pandas 3, so the course uses matplotlib
    and pandas' own plotting instead. (seaborn 0.13 or newer would fix this.)
  - SciPy fails to import, so pandas' density-curve plots (df.plot.kde, scatter_matrix with diagonal="kde")
    are not used; lessons 55 and 118 compute density curves with NumPy instead.
  - ffmpeg is not installed, so animations are saved as GIF, not MP4 (lesson 105 explains how MP4 would work).
