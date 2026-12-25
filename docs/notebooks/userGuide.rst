==========
User Guide
==========

The following notebooks show how to use gtfs-access in different case-study areas. They are based on open
data, which is downloaded when the notebooks are run, and the day of the analysis is chosen on the basis of
the timetables. The census data is obtained through ``census.py``, a file located next to the notebooks. It is
not part of gtfs-access and includes functions for Italy (ISTAT), England and Wales (ONS) and France (INSEE).

- **PTAL** computes PTAL in the Comune di Milano. It includes the access index, the access by mode and a
  comparison between morning and evening.
- **Service supply and corridors** describes the service in Milan: the departures at each stop, the trips
  during the day, headways, speeds and the frequency on each street.
- **Multiplex networks** analyses central Milan. It includes isochrones with and without the metro, the time
  saved by using public transport, the schools that can be reached from each place and their distribution,
  centrality and the effects of removing each mode.
- **Jobs within reach: the Liverpool City Region** computes how many workplaces of the 2021 Census can be
  reached by bus and train, on the basis of the timetable. It also analyses how they are distributed across
  residents and boroughs, and the contribution of the trains.
- **Jobs within reach: Grenoble, on foot and by wheelchair** computes how many jobs of the Sirene register can
  be reached by tram, bus and train, on the basis of the timetable, for all the residents and for the
  households in poverty. It also analyses the contribution of the trains, and how accessibility decreases when
  only step-free streets and accessible stops are used.
- **Validation: London** compares the results of ``compute_ptal`` with TfL's PTAL grid. It includes buses, the
  Underground and National Rail.

.. toctree::
   :maxdepth: 1

   PTAL <ptal.ipynb>
   Service supply and corridors <supply.ipynb>
   Multiplex networks <multiplex.ipynb>
   Jobs within reach: the Liverpool City Region <liverpool.ipynb>
   Jobs within reach: Grenoble <grenoble.ipynb>
   Validation: London <london_validation.ipynb>
