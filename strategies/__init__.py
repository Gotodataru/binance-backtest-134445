from .trend      import *
from .reversion  import *
from .momentum   import *
from .volatility import *
from .volume     import *
from .patterns   import *
from .combo      import *
from .crypto     import *

ALL_STRATEGIES = [
    # Trend
    EMAcrossover, MACDstrategy, SupertrendStrategy, DonchianBreakout,
    ADXTrend, HullMACross, ParabolicSAR, IchimokuStrategy, TripleEMA,
    # Reversion
    RSIreversion, BollingerBandsReversion, ZscoreReversion, CCIreversion,
    StochasticReversion, WilliamsRreversion, PercentBReversion, VWAPreversion,
    # Momentum
    AbsoluteMomentum, DualMomentum, ROCthreshold, SqueezeMomentum, PriceVolumeMomentum,
    # Volatility
    ATRbreakout, KeltnerBreakout, BBWidthSqueeze, VolatilityRegime, HVreversion,
    # Volume
    OBVtrend, CMFstrategy, VolumeSpike, VWAPcrossover,
    # Patterns
    DipBuying, PivotBounce, GapFill, InsideBarBreakout,
    # Combo
    BBRSIcombo, MACDRSIcombo, EMAVolumecombo, SupertrendRSI,
    DonchianADX, MACrossMACD, TripleScreen,
    # Crypto
    FundingReversion, FundingExtreme, BTCDominanceRegime,
    WeekendEffect, FearGreed, PostLiquidationBounce,
]
