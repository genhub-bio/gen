"""Optional DNA Chisel specifications and helpers for SequenceGraph.reverse_translate."""

try:
    import dnachisel as _chisel
except ModuleNotFoundError as error:
    if error.name != "dnachisel":
        raise
    raise ImportError(
        "Codon optimization requires DNA Chisel. "
        'To include it, install Gen with pip install "gen[codon]".'
    ) from error

AllowPrimer = _chisel.AllowPrimer
AvoidBlastMatches = _chisel.AvoidBlastMatches
AvoidChanges = _chisel.AvoidChanges
AvoidHairpins = _chisel.AvoidHairpins
AvoidHeterodimerization = _chisel.AvoidHeterodimerization
AvoidMatches = _chisel.AvoidMatches
AvoidPattern = _chisel.AvoidPattern
AvoidRareCodons = _chisel.AvoidRareCodons
AvoidStopCodons = _chisel.AvoidStopCodons
CodonOptimize = _chisel.CodonOptimize
DnaNotationPattern = _chisel.DnaNotationPattern
EnforceChanges = _chisel.EnforceChanges
EnforceChoice = _chisel.EnforceChoice
EnforceGCContent = _chisel.EnforceGCContent
EnforceMeltingTemperature = _chisel.EnforceMeltingTemperature
EnforcePatternOccurence = _chisel.EnforcePatternOccurence
EnforceRegionsCompatibility = _chisel.EnforceRegionsCompatibility
EnforceSequence = _chisel.EnforceSequence
EnforceTerminalGCContent = _chisel.EnforceTerminalGCContent
EnforceTranslation = _chisel.EnforceTranslation
EnzymeSitePattern = _chisel.EnzymeSitePattern
HarmonizeRCA = _chisel.HarmonizeRCA
HomopolymerPattern = _chisel.HomopolymerPattern
Location = _chisel.Location
MatchTargetCodonUsage = _chisel.MatchTargetCodonUsage
MaximizeCAI = _chisel.MaximizeCAI
MotifPssmPattern = _chisel.MotifPssmPattern
NoSolutionError = _chisel.NoSolutionError
RepeatedKmerPattern = _chisel.RepeatedKmerPattern
SequenceLengthBounds = _chisel.SequenceLengthBounds
SequencePattern = _chisel.SequencePattern
SpecEvaluation = _chisel.SpecEvaluation
Specification = _chisel.Specification
SpecificationSet = _chisel.SpecificationSet
UniquifyAllKmers = _chisel.UniquifyAllKmers

__all__ = [name for name in globals() if not name.startswith("_")]
