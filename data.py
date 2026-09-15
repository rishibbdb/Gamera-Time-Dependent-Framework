import numpy as np
import matplotlib
import matplotlib.pyplot as plt
# matplotlib.use('Agg')
import pandas as pd
# from data import DataDict
import time
import argparse
import sys
sys.path.append('/Users/rishi/Documents/Analysis/Sources/J1813/naima')

from astropy.table import Table, Column
from astropy.io import fits
from astropy.constants import c
import astropy.units as u
from astropy.modeling.powerlaws import PowerLaw1D, LogParabola1D

TeV_to_erg = 1.60218

datadir = "data/"
HessCompAData = Table.read(datadir+"HESSCompA.csv", format="csv")
HessCompAData["energy"].unit=u.TeV
HessCompAData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
HessCompAData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
HessCompAData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)


HessCompBData = Table.read(datadir+"HESSCompB.csv", format="csv")
HessCompBData["energy"].unit=u.TeV
HessCompBData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
HessCompBData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
HessCompBData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

JointHessCompAData = Table.read(datadir+"JointHESSCompAData.csv", format="csv")
JointHessCompAData["energy"].unit=u.TeV
JointHessCompAData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
JointHessCompAData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
JointHessCompAData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)


JointHessCompBData = Table.read(datadir+"JointHESSCompBData.csv", format="csv")
JointHessCompBData["energy"].unit=u.TeV
JointHessCompBData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
JointHessCompBData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
JointHessCompBData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)


radioData = Table.read(datadir+"RadioData.csv", format="csv")
radioData["energy"].unit=u.TeV
radioData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
radioData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
radioData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)


HAWCCompAData = Table.read(datadir+"FinalHAWCCompAData.csv", format="csv")
HAWCCompAData["energy"].unit=u.TeV
HAWCCompAData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
HAWCCompAData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
HAWCCompAData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)


HAWCCompBData = Table.read(datadir+"FinalHAWCCompBData.csv", format="csv")
HAWCCompBData["energy"].unit=u.TeV
HAWCCompBData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
HAWCCompBData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
HAWCCompBData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

V4641Data = Table.read(datadir+"V4641.csv", format="csv")
V4641Data["energy"].unit=u.TeV
V4641Data["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
V4641Data["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
V4641Data["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

fermisrcCData = Table.read(datadir+"fermisrcCData.csv", format="csv")
fermisrcCData["energy"].unit=u.TeV
fermisrcCData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
fermisrcCData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

fermisrcBData = Table.read(datadir+"fermisrcBData.csv", format="csv")
fermisrcBData["energy"].unit=u.TeV
fermisrcBData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
fermisrcBData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
fermisrcBData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

fermisrcAData = Table.read(datadir+"fermisrcAData.csv", format="csv")
fermisrcAData["energy"].unit=u.TeV
fermisrcAData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
fermisrcAData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
fermisrcAData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

xmmData = Table.read(datadir+"xmmData.csv", format="csv")
xmmData["energy"].unit=u.TeV
xmmData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
xmmData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
xmmData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

SwiftData = Table.read(datadir+"Swift.csv", format="csv")
SwiftData["energy"].unit=u.TeV
SwiftData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
SwiftData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
SwiftData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

chandraData = Table.read(datadir+"chandraData.csv", format="csv")
chandraData["energy"].unit=u.TeV
chandraData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
chandraData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
chandraData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

xmmcoreData = Table.read(datadir+"XMM-Core.csv", format="csv")
xmmcoreData["energy"].unit=u.TeV
xmmcoreData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
xmmcoreData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
xmmcoreData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

integralData = Table.read(datadir+"integralData.csv", format="csv")
integralData["energy"].unit=u.TeV
integralData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
integralData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
integralData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

testData = Table.read(datadir+"xxData.csv", format="csv")
testData["energy"].unit=u.TeV
testData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
testData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
testData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

atcaData = Table.read(datadir+"ATCAGX13.csv", format="csv")
atcaData["energy"].unit=u.TeV
atcaData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
atcaData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
atcaData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

batData = Table.read(datadir+"BATGX13.csv", format="csv")
batData["energy"].unit=u.TeV
batData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
batData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
batData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

vlacoreData = Table.read(datadir+"VLA-Core.csv", format="csv")
vlacoreData["energy"].unit=u.TeV
vlacoreData["flux"].unit=1*(u.erg)/(u.cm**2*u.s)
vlacoreData["flux_error_lo"].unit=1*(u.erg)/(u.cm**2*u.s)
vlacoreData["flux_error_hi"].unit=1*(u.erg)/(u.cm**2*u.s)

DataDict = {
    "XMM" : xmmData,
    "Integral" : integralData,
    "HawcCompA" : HAWCCompAData,
    "HawcCompB" : HAWCCompBData,
    "HessCompB"  : HessCompBData,
    "HessCompA"  : HessCompAData,
    "JointHessCompA"  : JointHessCompAData,
    "JointHessCompB"  : JointHessCompBData,
    "FermiA" : fermisrcAData,
    "FermiB" : fermisrcBData,
    "FermiC" : fermisrcCData,
    "Radio"     : radioData,
    "V4641": V4641Data,
    "Test": testData,
    "XMM-Core": xmmcoreData,
    "Chandra": chandraData,
    "ATCA": atcaData,
    "BAT": batData,
    "VLA-Core": vlacoreData,
    "Swift": SwiftData
}