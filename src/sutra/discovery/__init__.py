"""Label-free discovery methods over ordered unit vectors. Pure functions over arrays and texts,
shared by experiment modules (sutra/experiments) and the compose and parallels build stages.

  sequence     an edition as an ordered sequence of embedded native units
  lexical      tokens, inverse document frequency, sliding lexical cohesion and rare-token persistence
  signals      multiscale left/right context discontinuity at every gap between units
  boundaries   peak selection and penalized optimal partitioning into segments
  hierarchy    adjacent agglomeration, top-down splitting and discontinuous resumption
  align        anchors, anchor chaining, local alignment, constrained warping and transport
  calibration  hubness, background thresholds, empirical nulls and false-discovery control
  views        span-pair scores under independent views
  ranking      rank fusion, redundancy collapse and diversity
  metrics      boundary, composition, retrieval and alignment evaluation
  recipe       default parameters and the intrinsic and comparative pipelines
  lenses       three-lens discovery (moral, plot/action, motif), multi-tradition clusters and tradition maps
"""
