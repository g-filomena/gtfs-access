==========
User Guide
==========

Worked examples from open data that the notebooks download themselves, with the day of the
analysis taken from the timetables. They read the census with ``census.py``, next to
them: a few helpers, not part of gtfs-access, for Italy (ISTAT), England and Wales (ONS) and
France (INSEE).

- **PTAL** for the Comune di Milano: the access surface, access by mode, morning and evening;
- **Service supply and corridors** in Milan: departures per stop, the trips through the day,
  headways, speeds and the frequency on each street;
- **Multiplex networks** of central Milan: isochrones with and without the metro, the time
  public transport saves, the schools each place reaches and how evenly, centrality and the
  effect of removing each mode;
- **Jobs within reach: the Liverpool City Region**: the workplaces of the 2021 Census
  reached on the timetable, by bus and train, how evenly among residents and boroughs, and
  what the trains add;
- **Jobs within reach: Grenoble, on foot and by wheelchair**: the jobs of Sirene reached on
  the timetable, by tram, bus and train, for all residents and for households in poverty,
  what the trains add, and what is lost on step-free streets and accessible stops only;
- **Validation: London**: ``compute_ptal`` against TfL's PTAL grid, with buses, the
  Underground and National Rail.

.. toctree::
   :maxdepth: 1

   PTAL <ptal.ipynb>
   Service supply and corridors <supply.ipynb>
   Multiplex networks <multiplex.ipynb>
   Jobs within reach: the Liverpool City Region <liverpool.ipynb>
   Jobs within reach: Grenoble <grenoble.ipynb>
   Validation: London <london_validation.ipynb>
