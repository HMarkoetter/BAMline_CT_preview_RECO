



import os
os.environ['NUMEXPR_MAX_THREADS'] = '128'
os.environ['NUMEXPR_NUM_THREADS'] = '128'

import multiprocessing
multiprocessing.freeze_support()
import numpy
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.uic import loadUiType
from PIL import Image
import h5py
import tomopy
import math
import time
import csv
import cv2                                      #to install package with pycharm by finding "opencv-python"
from scipy.ndimage.filters import gaussian_filter, median_filter
from scipy.ndimage import shift
from scipy.ndimage import rotate
import pvaccess as pva                          #to install package with pycharm search for "pvapy"
from joblib import Parallel, delayed

import algotom.prep.removal as rem
import algotom.prep.calculation as calc
from pathlib import Path


# On-the-fly-CT Reco
version = "Version 2026.12.17 a"

# Phase retrieval (Paganin) filters across detector rows, so each reconstructed
# row needs its neighbours: the preview filters a slab around the slice and the
# volume reads this many extra rows above and below every block.
PHASE_ROW_MARGIN = 32
# tomopy runs phase retrieval in a multiprocessing.Pool (one process per core
# by default); Windows/Python 3.7 cannot handle pools above ~61 processes.
PHASE_NCORE = min(os.cpu_count() or 1, 32)

def _remove_all_stripe_worker(args):
    """Pool worker for algotom stripe removal on one sinogram (module level so Windows spawn can pickle it)."""
    sinogram, snr, la_size, sm_size = args
    return rem.remove_all_stripe(sinogram, snr, la_size, sm_size)

#Install ImageJ-PlugIn: EPICS AreaDetector NTNDA-Viewer, look for the channel specified here under channel_name, consider multiple users on servers!!!
channel_name = 'BAMline:CTReco_H'
#standard_path = "C:/temp/HDF5-Reading/220130_1734_604_J1_anode_half_cell_in-situ_Z30_Y5430_15000eV_1p44um_500ms/" # '/mnt/raid/CT/2022/'
standard_path = r'C:/delete/reg_data/18_230606_2044_AlTi_F_Ref_tomo___Z25_Y6500_25000eV_10x_400ms'

# load the UI next to this script, so the program can be started from any folder
ui_file = Path(__file__).resolve().parent / 'on_the_fly_CT_reco_hdf_dock_widget.ui'
Ui_on_the_fly_Window, Q_on_the_fly_Window = loadUiType(str(ui_file))  # connect to the GUI for the program

class On_the_fly_CT_tester(Ui_on_the_fly_Window, Q_on_the_fly_Window):



    def __init__(self):
        super(On_the_fly_CT_tester, self).__init__()
        self.setupUi(self)
        self.setWindowTitle('On-the-fly CT Reco')


        self.block_size = 256      #volume will be reconstructed blockwise to reduce needed RAM
        self.pre_reco = 127         #odd number of Pre-Recos for different CORs
        self.extend_FOV = 0.15      #the reconstructed area will be enlarged in order to allow off axis scans
        self.crop_offset = 0        #needed for proper volume cropping
        self.batch_CORs = [0,0,0]
        self.center_list = [-1, 0]
        self.COR_batch_Offset_Angle = 0


        #connect buttons to actions
        self.pushLoad.clicked.connect(self.set_path)
        self.pushReconstruct.clicked.connect(self.check_test_button)
        self.pushReconstruct_all.clicked.connect(self.reconstruct_all)
        self.slice_number.valueChanged.connect(self.check)
        self.spinBox_DF.valueChanged.connect(self.check)
        self.spinBox_back_illumination.valueChanged.connect(self.check)
        self.spinBox_ringradius.valueChanged.connect(self.check)
        self.checkBox_stripes.stateChanged.connect(self.check)
        self.stripes_snr.valueChanged.connect(self.check)
        self.stripes_la_size.valueChanged.connect(self.check)
        self.stripes_sm_size.valueChanged.connect(self.check)
        self.COR.valueChanged.connect(self.check)
        self.COR_roll.valueChanged.connect(self.check)
        self.COR_roll.valueChanged.connect(self.rotation_correction)
        self.Offset_Angle.valueChanged.connect(self.check)
        self.speed_W.valueChanged.connect(self.check)
        self.algorithm_list.currentIndexChanged.connect(self.check)
        self.comboBox_180_360.currentIndexChanged.connect(self.change_scan_type)
        self.filter_list.currentIndexChanged.connect(self.check)
        self.doubleSpinBox_distance_2.valueChanged.connect(self.check)
        self.doubleSpinBox_Energy_2.valueChanged.connect(self.check)
        self.doubleSpinBox_alpha_2.valueChanged.connect(self.check)
        self.checkBox_phase_2.stateChanged.connect(self.check)
        self.radioButton_32bit_float.clicked.connect(self.check)
        self.radioButton_16bit_integer.clicked.connect(self.check)
        self.int_low.valueChanged.connect(self.check)
        self.int_high.valueChanged.connect(self.check)
        self.spinBox_top.valueChanged.connect(self.update_window_size)
        self.spinBox_bottom.valueChanged.connect(self.update_window_size)
        self.spinBox_left.valueChanged.connect(self.update_window_size)
        self.spinBox_right.valueChanged.connect(self.update_window_size)
        self.COR_step_value = 2
        self.radioButton_CORstep2.toggled.connect(lambda: self.COR_step(step=2))
        self.radioButton_CORstep1.toggled.connect(lambda: self.COR_step(step=1))
        self.radioButton_CORstep0p5.toggled.connect(lambda: self.COR_step(step=0.5))
        self.radioButton_CORstep0p25.toggled.connect(lambda: self.COR_step(step=0.25))
        self.radioButton_CORstep2.setChecked(True)

        #### from tomostream.py, nikitinvv git, micha
        # pva type channel that contains projection and metadata
        # self.pva_structure = pva.Channel('PCO1600:Pva1:Image')

        # create pva type pv for reconstruction by copying metadata from the data pv, but replacing the sizes
        # This way the ADViewer (NDViewer) plugin can be also used for visualizing reconstructions.
        # pva_image_data = self.pva_structure.get('')
        # pva_image_dict = pva_image_data.getStructureDict()
        pva_image_dict = {'value': ({'booleanValue': [pva.ScalarType.BOOLEAN], 'byteValue':
            [pva.ScalarType.BYTE], 'shortValue': [pva.ScalarType.SHORT], 'intValue':
                                         [pva.ScalarType.INT], 'longValue': [pva.ScalarType.LONG], 'ubyteValue':
                                         [pva.ScalarType.UBYTE], 'ushortValue': [pva.ScalarType.USHORT], 'uintValue':
                                         [pva.ScalarType.UINT], 'ulongValue': [pva.ScalarType.ULONG], 'floatValue':
                                         [pva.ScalarType.FLOAT], 'doubleValue': [pva.ScalarType.DOUBLE]},), 'codec':
                              {'name': pva.ScalarType.STRING, 'parameters': ()}, 'compressedSize':
                              pva.ScalarType.LONG, 'uncompressedSize': pva.ScalarType.LONG, 'dimension':
                              [{'size': pva.ScalarType.INT, 'offset': pva.ScalarType.INT, 'fullSize':
                                  pva.ScalarType.INT, 'binning': pva.ScalarType.INT, 'reverse':
                                    pva.ScalarType.BOOLEAN}], 'uniqueId': pva.ScalarType.INT, 'dataTimeStamp':
                              {'secondsPastEpoch': pva.ScalarType.LONG, 'nanoseconds': pva.ScalarType.INT,
                               'userTag': pva.ScalarType.INT}, 'attribute':
                              [{'name': pva.ScalarType.STRING, 'value': (), 'descriptor': pva.ScalarType.STRING,
                                'sourceType': pva.ScalarType.INT, 'source': pva.ScalarType.STRING}], 'descriptor':
                              pva.ScalarType.STRING, 'alarm': {'severity': pva.ScalarType.INT, 'status':
            pva.ScalarType.INT, 'message': pva.ScalarType.STRING}, 'timeStamp':
                              {'secondsPastEpoch': pva.ScalarType.LONG, 'nanoseconds': pva.ScalarType.INT, 'userTag':
                                  pva.ScalarType.INT}, 'display': {'limitLow': pva.ScalarType.DOUBLE, 'limitHigh':
            pva.ScalarType.DOUBLE, 'description': pva.ScalarType.STRING, 'format':
                                                                       pva.ScalarType.STRING,
                                                                   'units': pva.ScalarType.STRING}}

        self.pv_rec = pva.PvObject(pva_image_dict)
        self.pvaServer = pva.PvaServer(channel_name, self.pv_rec)
        self.Qchannel_name.setText(channel_name)
        self.pvaServer.start()

    def check(self):  # AUTO UPDATE ON/OFF?

        if self.auto_update.isChecked():
            self.check_test_button()
        return

    def rotation_correction(self):      # display the CAM-ROT correction
        CAM_rot = (numpy.arctan(self.COR_roll.value()))*180/math.pi
        s = "{:.3f}".format(CAM_rot)
        self.label_26.setText('CAM-rot rel: '+ s + '°')

    def update_window_size(self):
        self.new = 1
        # update possible range for crop inputs
        # print(self.slice_size)
        self.spinBox_left.setMaximum(self.slice_size - self.spinBox_right.value() - 1)
        self.spinBox_right.setMaximum(self.slice_size - self.spinBox_left.value() - 1)
        self.spinBox_top.setMaximum(self.slice_size - self.spinBox_bottom.value() - 1)
        self.spinBox_bottom.setMaximum(self.slice_size - self.spinBox_top.value() - 1)
        self.check()

    def check_test_button(self):
        # check what is still in RAM and does not need to be loaded
        required_state = ('Norm', 'slice_in_ram', 'ringradius_in_RAM', 'spinBox_DF_in_ram',
                          'spinBox_back_illumination_in_ram', 'number_of_FFs_in_ram',
                          'FF_before_after_in_ram', 'stripes_in_ram')
        if not all(hasattr(self, name) for name in required_state):
            return
        if self.slice_in_ram != self.slice_number.value() or self.ringradius_in_RAM != self.spinBox_ringradius.value() or self.stripes_in_ram != self.norm_stripe_state() or self.spinBox_DF_in_ram != self.spinBox_DF.value() or self.spinBox_back_illumination_in_ram != self.spinBox_back_illumination.value() or self.number_of_FFs_in_ram != self.spinBox_number_FFs.value() or self.FF_before_after_in_ram != self.FF_before_after_checkbox.isChecked():
            self.load()
        else:
            self.check_batch_CORs()
        return

    def batch_settings(self):
        """Settings (besides COR and offset angle) that the COR-batch in RAM depends on."""
        return (self.algorithm_list.currentText(), self.filter_list.currentText(), self.speed_W.value(),
                self.comboBox_180_360.currentText(), self.COR_step_value, self.checkBox_phase_2.isChecked(),
                self.pixel_size.value(), self.doubleSpinBox_distance_2.value(),
                self.doubleSpinBox_Energy_2.value(), self.doubleSpinBox_alpha_2.value(), self.stripe_settings())

    def check_batch_CORs(self):
        # the COR-batch in RAM is only valid for the settings it was reconstructed with
        if getattr(self, 'batch_settings_in_ram', None) != self.batch_settings():
            self.reconstruct()
            return
        # check what CORs are already in RAM and do not need to be reconstructed
        COR_in_list = numpy.where(self.batch_CORs == [
            self.COR.value() + self.COR_roll.value() * self.slice_number.value() + round(
                (self.extend_FOV_fixed_ImageJ_Stream) * self.full_size)])[0]
        # print('comparing with batch_CORs: ', self.batch_CORs)
        # print('COR.value: ', self.COR.value())
        # print('COR extended FOV: ', self.COR.value() + self.COR_roll.value() * self.slice_number.value() + round((self.extend_FOV_fixed_ImageJ_Stream) * self.full_size))

        if COR_in_list.size > 0:
            print('COR already reconstructed. Display from RAM. COR_in_list position: ', COR_in_list[0], ' of ',
                  self.pre_reco, self.batch_CORs[COR_in_list[0]])
            print('Type:', type(self.batch_CORs[COR_in_list[0]]))
            self.slice = self.recon_stack[COR_in_list[0], :, :]

            # trim reconstructed slice
            if self.comboBox_180_360.currentText() == '180 - axis centered':
                self.slice = self.slice[round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size): -round(
                    self.extend_FOV_fixed_ImageJ_Stream * self.full_size), round(
                    self.extend_FOV_fixed_ImageJ_Stream * self.full_size): -round(
                    self.extend_FOV_fixed_ImageJ_Stream * self.full_size)]
                # slices = slices[:, : ,: ]
            else:
                self.slice = self.slice[round((self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size): -round(
                    (self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size), round(
                    (self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size): -round(
                    (self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size)]
            self.slice_size = self.slice.shape[1]

            self.slices = numpy.stack([self.slice] * 2, axis=0)

            self.slices = tomopy.circ_mask(self.slices, axis=0, ratio=1.0)

            self.slice = self.slices[0, :, :]

            if self.COR_batch_Offset_Angle != self.Offset_Angle.value():
                self.slice = rotate(self.slice, self.Offset_Angle.value() - self.COR_batch_Offset_Angle, axes=(1, 0),
                                    reshape=False, order=3, mode='constant', cval=0.0, prefilter=False)

            if self.checkBox_ruler.isChecked():
                self.add_ruler()

            # crop before sending to ImageJ     USER-CROP
            original_reconstruction = self.slice[
                self.spinBox_top.value():-self.spinBox_bottom.value() - 1, self.spinBox_left.value():-self.spinBox_right.value() - 1]
            # print('original_reconstruction.shape', original_reconstruction.shape)

            # set image dimensions only for the first time or when scan-type was changed
            if self.new == 1:
                self.pv_rec['dimension'] = [
                    {'size': original_reconstruction.shape[1], 'fullSize': original_reconstruction.shape[1],
                     'binning': 1},
                    {'size': original_reconstruction.shape[0], 'fullSize': original_reconstruction.shape[0],
                     'binning': 1}]
                self.new = 0

            # if self.radioButton_16bit_integer.isChecked() == True:
            #    self.ima3 = 65535 * (original_reconstruction - self.int_low.value()) / (self.int_high.value() - self.int_low.value())
            #    self.ima3 = numpy.clip(self.ima3, 1, 65534)
            #    self.ima3 = numpy.around(self.ima3)
            #    print('slice_show.shape',self.ima3.shape)

            # scaling µ taking into account the pixel size
            scale_factor = 10000.0 * (1.0 / self.pixel_size.value())

            # 16-bit integer conversion with low and high value
            if self.radioButton_16bit_integer.isChecked():
                int_low_val = self.int_low.value()
                int_high_val = self.int_high.value()
                range_val = int_high_val - int_low_val
                inv_range = 65535.0 / range_val  # ← einmalige Division
                self.ima3 = numpy.clip((original_reconstruction * scale_factor - int_low_val) * inv_range, 0,
                                       65535).astype(numpy.float32)

                # write result to pv
                self.pv_rec['value'] = ({'floatValue': self.ima3.flatten()},)

            # keep 32-bit float with real µ values
            if self.radioButton_32bit_float.isChecked() == True:
                self.slice_show = original_reconstruction * scale_factor

                # write result to pv
                self.pv_rec['value'] = ({'floatValue': self.slice_show.flatten()},)
                # print('Reconstructed Slice is', self.slice_show.shape)


        else:
            self.reconstruct()
        return

    def COR_step(self, step):
        self.COR.setSingleStep(step)
        self.COR_step_value = step
        return

    def buttons_deactivate_all(self):
        self.comboBox_180_360.setEnabled(False)
        self.spinBox_ringradius.setEnabled(False)
        for stripe_widget in (self.checkBox_stripes, self.stripes_snr, self.stripes_la_size, self.stripes_sm_size):
            stripe_widget.setEnabled(False)
        self.spinBox_DF.setEnabled(False)
        self.spinBox_back_illumination.setEnabled(False)
        self.pushLoad.setEnabled(False)

        self.slice_number.setEnabled(False)
        self.COR.setEnabled(False)
        self.COR_roll.setEnabled(False)
        self.Offset_Angle.setEnabled(False)
        self.speed_W.setEnabled(False)
        self.pushReconstruct.setEnabled(False)
        self.algorithm_list.setEnabled(False)
        self.filter_list.setEnabled(False)

        self.checkBox_phase_2.setEnabled(False)
        self.doubleSpinBox_distance_2.setEnabled(False)
        self.doubleSpinBox_Energy_2.setEnabled(False)
        self.doubleSpinBox_alpha_2.setEnabled(False)

        self.spinBox_first.setEnabled(False)
        self.spinBox_last.setEnabled(False)
        self.spinBox_left.setEnabled(False)
        self.spinBox_right.setEnabled(False)
        self.spinBox_top.setEnabled(False)
        self.spinBox_bottom.setEnabled(False)
        # self.push_Crop_volume.setEnabled(False)

        self.pushReconstruct_all.setEnabled(False)
        self.int_low.setEnabled(False)
        self.int_high.setEnabled(False)
        self.hdf_chunking_x.setEnabled(False)
        self.hdf_chunking_y.setEnabled(False)

    def buttons_activate_load(self):
        self.comboBox_180_360.setEnabled(True)
        self.spinBox_ringradius.setEnabled(True)
        for stripe_widget in (self.checkBox_stripes, self.stripes_snr, self.stripes_la_size, self.stripes_sm_size):
            stripe_widget.setEnabled(True)
        self.spinBox_DF.setEnabled(True)
        self.spinBox_back_illumination.setEnabled(True)
        self.pushLoad.setEnabled(True)

    def buttons_activate_reco(self):
        self.slice_number.setEnabled(True)
        self.COR.setEnabled(True)
        self.COR_roll.setEnabled(True)
        self.Offset_Angle.setEnabled(True)
        self.speed_W.setEnabled(True)
        self.pushReconstruct.setEnabled(True)
        self.algorithm_list.setEnabled(True)
        self.filter_list.setEnabled(True)

        self.checkBox_phase_2.setEnabled(True)
        self.doubleSpinBox_distance_2.setEnabled(True)
        self.doubleSpinBox_Energy_2.setEnabled(True)
        self.doubleSpinBox_alpha_2.setEnabled(True)

    def buttons_activate_reco_all(self):
        self.pushReconstruct_all.setEnabled(True)
        self.int_low.setEnabled(True)
        self.int_high.setEnabled(True)
        self.hdf_chunking_x.setEnabled(True)
        self.hdf_chunking_y.setEnabled(True)
        self.radioButton_16bit_integer.setEnabled(True)
        self.radioButton_32bit_float.setEnabled(True)
        self.save_tiff.setEnabled(True)
        self.save_hdf5.setEnabled(True)
        self.auto_update.setEnabled(True)
        self.spinBox_first.setEnabled(True)
        self.spinBox_last.setEnabled(True)

    def buttons_activate_crop_volume(self):
        self.spinBox_first.setEnabled(True)
        self.spinBox_last.setEnabled(True)
        self.spinBox_left.setEnabled(True)
        self.spinBox_right.setEnabled(True)
        self.spinBox_top.setEnabled(True)
        self.spinBox_bottom.setEnabled(True)
        # self.push_Crop_volume.setEnabled(True)

    def set_path(self):
        # grey out the buttons while program is busy
        self.buttons_deactivate_all()
        self.pushReconstruct.setText('Busy')
        self.pushReconstruct_all.setText('Busy\n')
        self.new = 1
        self.extend_FOV_fixed_ImageJ_Stream = 0.15

        # ask for hdf5-file
        path_klick = QtWidgets.QFileDialog.getOpenFileName(self, 'Select hdf5-file, please.', standard_path)

        if path_klick[0]:
            self.path_klick = path_klick[0]
            print('path klicked: ', self.path_klick)
            self.cut_path_name()
        else:
            print("User cancelled the dialog.")
            self.buttons_activate_load()

    def cut_path_name(self):
        # analyse and cut the path in pieces and get relevant information from raw-file
        htap = self.path_klick[::-1]
        self.path_in = self.path_klick[0: len(htap) - htap.find('/') - 1: 1]
        ni_htap = self.path_in[::-1]
        self.last_folder = self.path_in[len(ni_htap) - ni_htap.find('/') - 1::1]
        print('self.last_folder', self.last_folder)

        self.namepart = self.path_klick[len(htap) - htap.find('/') - 1: len(htap) - htap.find('.') - 1: 1]
        self.filetype = self.path_klick[len(htap) - htap.find('.') - 1: len(htap):1]

        self.base_folder = self.path_in[: len(htap) - len(self.last_folder) - len(self.namepart) - len(self.filetype)]
        print('self.base_folder', self.base_folder)
        redlof_esab = self.base_folder[::-1]

        self.sample_folder_name = self.base_folder[len(redlof_esab) - redlof_esab.find('/') - 1::1]
        print('sample_folder_name', self.sample_folder_name)

        print('chopped path: ', self.path_in, '  ', self.last_folder, '  ', self.namepart, '  ', self.filetype)
        self.Sample.setText(self.path_klick)

        # link a volume to the hdf-file
        f = h5py.File(self.path_klick, 'r')
        self.vol_proxy = f['/entry/data/data']
        print('raw data volume size: ', self.vol_proxy.shape)

        # get the image dimensions and prefill slice number
        print('self.vol_proxy.shape[1] ', self.vol_proxy.shape[1])
        print('round(self.vol_proxy.shape[1]/2) ', round(self.vol_proxy.shape[1] / 2))

        self.slice_number.setMaximum(self.vol_proxy.shape[1] - 1)
        print('set Maximum')
        self.slice_number.setMinimum(0)
        print('set Minimum')
        time.sleep(1)
        self.slice_number.setValue(round(self.vol_proxy.shape[
                                             1] / 2))  # be careful with an infinite loop when setValue actually triggers valueChanged. Therefore, auto_update starts off
        print('set middle height as slice number:  ', self.slice_number.value())
        self.slice_number.setEnabled(True)

        # get rotation angles
        # self.line_proxy = f['/entry/instrument/NDAttributes/CT_MICOS_W']
        # self.line_proxy = f['/entry/instrument/NDAttributes/SAMPLE_MICOS_W1']
        #self.line_proxy = f['/entry/instrument/NDAttributes/SAMPLE_MICOS_W2']
        self.line_proxy = f['/entry/instrument/NDAttributes/SAMPLE_MICOS_piezos']
        # self.line_proxy = f['/entry/instrument/NDAttributes/SAMPLE_HUBER_W']
        #self.line_proxy = f['/entry/instrument/NDAttributes/AEROTECH_W']
        #self.line_proxy = f['/entry/instrument/NDAttributes/SAMPLE_W']
        # print('self.line_proxy', self.line_proxy)
        if self.FF_before_after_checkbox.isChecked():
            print('---------------------FF before after--------------------------------')
            self.graph = numpy.array(self.line_proxy[self.spinBox_number_FFs.value():-self.spinBox_number_FFs.value()])
        else:
            self.graph = numpy.array(self.line_proxy[self.spinBox_number_FFs.value():])
        print('found number of angles:  ', self.graph.shape, '      angles: ', self.graph)

        # find rotation start
        i = 0
        while round(self.graph[i]) < 1:  # notice the last projection at below 0.5°
            self.last_zero_proj = i + 3  # assumes 3 images for speeding up the motor
            i = i + 1
        # print(self.graph[1021:1500])
        print('Last projection at 0 degree/still speeding up: number', self.last_zero_proj)

        if self.COR.value() == 0:
            self.COR.setValue(round(self.vol_proxy.shape[2] / 2))
            print('COR.setValue', round(self.vol_proxy.shape[2] / 2))

        # prefill cropping
        self.spinBox_first.setValue(0)
        self.spinBox_last.setValue(self.vol_proxy.shape[1] - 1)
        print('set possible crop range')

        # get and prefill pixel_size
        if '/entry/instrument/NDAttributes/CT_Pixelsize' in f:
            self.pixel_proxy = f['/entry/instrument/NDAttributes/CT_Pixelsize']
            print('self.pixel_proxy', self.pixel_proxy[0], self.pixel_proxy[-1])
            self.pixel_size.setValue(self.pixel_proxy[0])
        else:
            self.pixel_size.setValue(1)
            print('pixel size not found')
        self.pixel_size.setEnabled(True)

        # get and prefill energy
        if '/entry/instrument/NDAttributes/DMM_Energy' in f:
            self.energy_proxy = f['/entry/instrument/NDAttributes/DMM_Energy']
            print('self.energy_proxy', self.energy_proxy[0], self.energy_proxy[-1])
            self.doubleSpinBox_Energy_2.setValue(self.energy_proxy[0])
        else:
            self.doubleSpinBox_Energy_2.setValue(1)
            print('Energy size not found')
        self.doubleSpinBox_Energy_2.setEnabled(True)

        # get and prefill distance
        if '/entry/instrument/NDAttributes/CT-Kamera-Z' in f:
            self.distance_proxy = f['/entry/instrument/NDAttributes/CT-Kamera-Z']
            print('self.distance_proxy', self.distance_proxy[0], self.distance_proxy[-1])
            self.doubleSpinBox_distance_2.setValue((self.distance_proxy[0] + 25) / 10)
        else:
            self.doubleSpinBox_distance_2.setValue(1)
            print('Distance not found')
        self.doubleSpinBox_distance_2.setEnabled(True)

        self.load()

    def change_scan_type(self):
        self.new = 1

        if self.comboBox_180_360.currentText() == '180 - axis centered':
            self.extend_FOV_fixed_ImageJ_Stream = 0.05
        else:
            self.extend_FOV_fixed_ImageJ_Stream = 1.15
        print('extend FOV', self.extend_FOV_fixed_ImageJ_Stream)

        self.check()

    def load(self):
        self.buttons_deactivate_all()

        # FF before

        # FF after

        if self.FF_before_after_checkbox.isChecked():
            FFs1 = self.vol_proxy[-self.spinBox_number_FFs.value():, self.slice_number.value(), :]
            FFs2 = self.vol_proxy[0:self.spinBox_number_FFs.value(), self.slice_number.value(), :]
            FFmean1 = numpy.mean(FFs1, axis=0, dtype=numpy.float32)
            FFmean2 = numpy.mean(FFs2, axis=0, dtype=numpy.float32)
            FFmean = (FFmean1 + FFmean2) / 2
            print('FFs for normalization ', self.spinBox_number_FFs.value(), FFmean.shape)
            print('Flat-fields before and after')
            Sino = self.vol_proxy[
                self.spinBox_number_FFs.value():-self.spinBox_number_FFs.value(), self.slice_number.value(), :]


        else:
            FFs = self.vol_proxy[0:self.spinBox_number_FFs.value(), self.slice_number.value(), :]
            FFmean = numpy.mean(FFs, axis=0, dtype=numpy.float32)
            print('FFs for normalization ', self.spinBox_number_FFs.value(), FFmean.shape)
            Sino = self.vol_proxy[self.spinBox_number_FFs.value():, self.slice_number.value(), :]

        print('FFs for normalization ', self.spinBox_number_FFs.value(), FFmean.shape)
        self.Norm = numpy.divide(numpy.subtract(Sino, self.spinBox_DF.value()), numpy.subtract(FFmean,
                                                                                               self.spinBox_DF.value() + self.spinBox_back_illumination.value()))
        # self.Norm = numpy.divide(Sino, FFmean)
        print('Norm shape', self.Norm.shape)
        # with phase retrieval on, the preview uses phase_preview_row() (stripes removed there) instead of self.Norm
        if self.checkBox_stripes.isChecked() and not self.checkBox_phase_2.isChecked():
            self.Norm = self.remove_stripes(self.Norm[:, numpy.newaxis, :])[:, 0, :]
        self.stripes_in_ram = self.norm_stripe_state()
        self.number_of_FFs_in_ram = self.spinBox_number_FFs.value()
        self.FF_before_after_in_ram = self.FF_before_after_checkbox.isChecked()
        self.spinBox_DF_in_ram = self.spinBox_DF.value()
        self.spinBox_back_illumination_in_ram = self.spinBox_back_illumination.value()
        self.slice_in_ram = self.slice_number.value()
        self.ringradius_in_RAM = self.spinBox_ringradius.value()
        print('set Slice in RAM')
        self.w = self.graph  # no need to load the angles each time a new slice is picked
        print('set angles in self.w')

        # Ring artifact handling

        if self.spinBox_ringradius.value() != 0:
            print('ring handling')

            # self.Norm = rem.remove_stripe_based_sorting(self.Norm, size=self.spinBox_ringradius.value())
            # self.Norm = rem.remove_all_stripe(self.Norm, snr=3.1, la_size=self.spinBox_ringradius.value(), sm_size=21) # ONLY 2D????

            self.proj_sum = numpy.mean(self.Norm, axis=0)
            self.proj_sum_2d = numpy.zeros((1, self.proj_sum.shape[0]), dtype=numpy.float32)
            self.proj_sum_2d[0, :] = self.proj_sum
            print('proj_sum dimensions', self.proj_sum.shape)
            print('proj_sum_2d dimensions', self.proj_sum_2d.shape)

            proj_sum_filtered = median_filter(self.proj_sum_2d, size=(1, self.spinBox_ringradius.value()),
                                              mode='nearest')
            print('proj_sum_filtered dimensions', proj_sum_filtered.shape)
            correction_map = numpy.divide(self.proj_sum_2d, proj_sum_filtered)
            correction_map = numpy.clip(correction_map, 0.5, 2.0)
            print('correction_map dimensions', correction_map.shape, 'correction_map min vs max',
                  numpy.amin(correction_map), numpy.amax(correction_map))

            self.Norm = numpy.divide(self.Norm, correction_map[0, :])

            # i=0
            # while i < self.Norm.shape[0]:
            #    self.Norm[i, :] = numpy.divide(self.Norm[i, :], correction_map[0,:])
            #    self.progressBar.setValue((i + 1) * 100 / self.Norm.shape[0])
            #    QtWidgets.QApplication.processEvents()
            #    i = i+1

            print('Norm.shape', self.Norm.shape)
            print('finished ring handling')
        else:
            print('did not do ring handling')

        # prefill rotation-speed[°/img]
        # Polynom fit for the angles, changed /4 to /2 and 3/4 to 7/8
        poly_coeff = numpy.polyfit(
            numpy.arange(len(self.w[round((self.w.shape[0] + 1) / 4): round((self.w.shape[0] + 1) * 7 / 8)])),
            self.w[round((self.w.shape[0] + 1) / 4): round((self.w.shape[0] + 1) * 7 / 8)], 1, rcond=None, full=False,
            w=None, cov=False)
        print('Polynom coefficients', poly_coeff, '   Detected angular step per image: ', poly_coeff[0])
        self.speed_W.setValue(poly_coeff[0])
        print('Last projection at 0 degree/still speeding up: image number', self.last_zero_proj)

        time.sleep(1)  # ???

        # ungrey the buttons for further use of the program
        self.buttons_activate_load()
        self.buttons_activate_reco()
        self.buttons_activate_crop_volume()
        self.buttons_activate_reco_all()
        print('Loading/changing slice complete!')

        self.reconstruct()

    def normalize_rows(self, row_start, row_stop):
        """Dark/flat-normalised, ring-corrected projections for detector rows [row_start, row_stop).

        Returns float32 [projections, rows, columns], same processing as load() / reconstruct_all().
        """
        number_of_flats = self.spinBox_number_FFs.value()
        rows = slice(row_start, row_stop)
        if self.FF_before_after_checkbox.isChecked():
            FFmean = (numpy.mean(self.vol_proxy[-number_of_flats:, rows, :], axis=0, dtype=numpy.float32) +
                      numpy.mean(self.vol_proxy[:number_of_flats, rows, :], axis=0, dtype=numpy.float32)) / 2
            Sino = self.vol_proxy[number_of_flats:-number_of_flats, rows, :].astype(numpy.float32)
        else:
            FFmean = numpy.mean(self.vol_proxy[:number_of_flats, rows, :], axis=0, dtype=numpy.float32)
            Sino = self.vol_proxy[number_of_flats:, rows, :].astype(numpy.float32)

        norm = numpy.divide(
            Sino - self.spinBox_DF.value(),
            FFmean - self.spinBox_DF.value() - self.spinBox_back_illumination.value(),
            dtype=numpy.float32,
        )

        if self.checkBox_stripes.isChecked():
            norm = self.remove_stripes(norm)

        if self.spinBox_ringradius.value() != 0:
            proj_sum = numpy.mean(norm, axis=0)
            proj_sum_filtered = median_filter(proj_sum, size=(1, self.spinBox_ringradius.value()), mode='nearest')
            correction_map = numpy.clip(numpy.divide(proj_sum, proj_sum_filtered), 0.5, 2.0)
            norm /= correction_map
        return norm

    def stripe_settings(self):
        """Current algotom stripe-removal settings, or None when it is off."""
        if not self.checkBox_stripes.isChecked():
            return None
        return (self.stripes_snr.value(), self.stripes_la_size.value(), self.stripes_sm_size.value())

    def norm_stripe_state(self):
        """Stripe settings that self.Norm (single-row preview without phase retrieval) was built with."""
        return None if self.checkBox_phase_2.isChecked() else self.stripe_settings()

    def remove_stripes(self, norm):
        """algotom remove_all_stripe on every sinogram (axis 1) of normalised data [projections, rows, columns]."""
        snr, la_size, sm_size = self.stripe_settings()
        t0 = time.time()
        norm = numpy.nan_to_num(norm, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
        if norm.shape[1] == 1:
            out = rem.remove_all_stripe(norm[:, 0, :], snr, la_size, sm_size)[:, numpy.newaxis, :]
        else:
            # one sinogram per task; processes are ~7x faster than algotom's thread backend here
            # (joblib's process backend does not start on this Python 3.7 / Windows env)
            jobs = [(numpy.ascontiguousarray(norm[:, r, :]), snr, la_size, sm_size) for r in range(norm.shape[1])]
            with multiprocessing.Pool(min(PHASE_NCORE, len(jobs))) as pool:
                out = numpy.stack(pool.map(_remove_all_stripe_worker, jobs, chunksize=1), axis=1)
        print('algotom stripe removal (snr {}, la {}, sm {}) on {} sinograms: {:.1f} s'.format(
            snr, la_size, sm_size, norm.shape[1], time.time() - t0))
        return numpy.asarray(out, dtype=numpy.float32)

    def phase_retrieval(self, transmission):
        """Paganin phase retrieval on normalised transmission [projections, rows, columns].

        Applied before -log, as tomopy expects. tomopy's filter loses its
        normalisation for an odd number of rows (1 row -> x0.22 at alpha 1e-3),
        so an odd row count is padded by one replicated row and cropped again.
        """
        rows = transmission.shape[1]
        transmission = numpy.nan_to_num(transmission, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
        if rows % 2:
            transmission = numpy.concatenate([transmission, transmission[:, -1:, :]], axis=1)
        transmission = tomopy.prep.phase.retrieve_phase(transmission,
                                                        pixel_size=self.pixel_size.value() / 1e4,
                                                        dist=self.doubleSpinBox_distance_2.value(),
                                                        energy=self.doubleSpinBox_Energy_2.value(),
                                                        alpha=self.doubleSpinBox_alpha_2.value(),
                                                        pad=True, ncore=PHASE_NCORE)
        return transmission[:, :rows, :]

    def phase_preview_row(self):
        """Phase-retrieved sinogram of the current slice, filtered as part of a slab of neighbouring rows."""
        slice_idx = self.slice_number.value()
        key = (self.path_klick, slice_idx, self.spinBox_DF.value(), self.spinBox_back_illumination.value(),
               self.spinBox_number_FFs.value(), self.FF_before_after_checkbox.isChecked(),
               self.spinBox_ringradius.value(), self.stripe_settings(), self.pixel_size.value(), self.doubleSpinBox_distance_2.value(),
               self.doubleSpinBox_Energy_2.value(), self.doubleSpinBox_alpha_2.value())
        if getattr(self, 'phase_preview_key', None) != key:
            row_start = max(0, slice_idx - PHASE_ROW_MARGIN)
            row_stop = min(self.vol_proxy.shape[1], slice_idx + PHASE_ROW_MARGIN)
            print('phase retrieval on rows', row_start, 'to', row_stop, 'for preview slice', slice_idx)
            slab = self.phase_retrieval(self.normalize_rows(row_start, row_stop))
            self.phase_preview_row_cache = numpy.ascontiguousarray(slab[:, slice_idx - row_start, :])
            self.phase_preview_key = key
        return self.phase_preview_row_cache

    def reconstruct(self):

        # grey out the buttons while program is busy
        self.buttons_deactivate_all()
        self.pushReconstruct.setText('Busy')
        self.pushReconstruct_all.setText('Busy\n')

        QtWidgets.QApplication.processEvents()
        # print('def reconstruct')

        self.full_size = self.Norm.shape[1]
        self.number_of_projections = self.Norm.shape[0]

        # check if the scan was 180° or 360°
        if self.graph[-1] >= 350:
            self.number_of_used_projections = round(360 / self.speed_W.value())
            print('360°')
        else:
            # print('smaller than 3/2 Pi')
            self.number_of_used_projections = round(180 / self.speed_W.value())
            print('180°')
        print('number of projections used for reconstruction (omitting those above 180°/360°: )',
              self.number_of_used_projections)

        # create list with all projection angles
        new_list = (numpy.arange(
            self.number_of_used_projections) * self.speed_W.value() + self.Offset_Angle.value()) * math.pi / 180

        # create list with COR-positions of projections
        if self.comboBox_180_360.currentText() == '360 - axis right':
            self.center_list = [self.COR.value() + self.COR_roll.value() * self.slice_number.value() + round(
                (self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size)] * (self.number_of_used_projections)
            # self.center_list = [self.COR.value() +  self.full_size] * (self.number_of_used_projections)
        else:
            self.center_list = [self.COR.value() + self.COR_roll.value() * self.slice_number.value() + round(
                self.extend_FOV_fixed_ImageJ_Stream * self.full_size)] * (self.number_of_used_projections)

        # create one sinogram in the form [z, y, x]
        projection_stop = min(self.last_zero_proj + self.number_of_used_projections, self.Norm.shape[0])
        transposed_sinos = numpy.zeros((projection_stop - self.last_zero_proj, 1, self.full_size), dtype=numpy.float32)
        if self.checkBox_phase_2.isChecked():
            # phase retrieval needs neighbouring rows and runs on transmission, before padding and -log
            transposed_sinos[:, 0, :] = self.phase_preview_row()[self.last_zero_proj:projection_stop, :]
        else:
            transposed_sinos[:, 0, :] = self.Norm[self.last_zero_proj:projection_stop, :]

        # extend data with calculated parameter, compute logarithm, remove NaN-values
        extended_sinos = tomopy.minus_log(transposed_sinos)
        extended_sinos = numpy.nan_to_num(extended_sinos, copy=True, nan=1.0, posinf=1.0, neginf=1.0)
        extended_sinos = tomopy.misc.morph.pad(extended_sinos, axis=2,
                                               npad=round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size),
                                               mode='edge')

        # for 360° scans crop the padded area opposite of the axis
        print('cropping empty area')
        print(extended_sinos.shape)
        if self.comboBox_180_360.currentText() == '360 - axis right':
            # extended_sinos = extended_sinos[:,:, round((self.extend_FOV_fixed_ImageJ_Stream -1) * self.full_size) : ]
            extended_sinos = extended_sinos[:, :, self.full_size:]

        elif self.comboBox_180_360.currentText() == '360 - axis left':
            # extended_sinos = extended_sinos[:,:, : - round((self.extend_FOV_fixed_ImageJ_Stream -1) * self.full_size)]
            extended_sinos = extended_sinos[:, :, : - self.full_size]

        print('extended_sinos.shape', extended_sinos.shape)

        print('ring_filter sino_shape', extended_sinos[:, 0, :].shape)

        # extended_sinos[:,0,:] = rem.remove_stripe_based_sorting(extended_sinos[:,0,:], size=21)
        # extended_sinos = algotom.prep.removal.remove_stripe_based_filtering(extended_sinos, sigma=3, size=21)
        # center = calc.find_center_vo(extended_sinos[:,0,:], extended_sinos.shape[2] // 2 - 50, extended_sinos.shape[2] // 2 + 50)
        # print('AUTO-CENTER:', center + round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size))

        # reconstruct COR-batch

        shifts = numpy.linspace(-((self.pre_reco - 1) * self.COR_step_value / 2), ((self.pre_reco - 1) * self.COR_step_value / 2),
                                num=self.pre_reco)  # z.B. -5 up to +5 Pixel => pre_reco = 21; -31.5 up to +31.5 => pre_reco = 127
        self.batch_CORs = shifts + self.center_list[0]
        print('batch CORs ', self.batch_CORs)

        print('generating COR-batch', shifts, self.batch_CORs)
        extended_sinos_vol = numpy.stack([extended_sinos[:, 0, :]] * shifts.shape[0], axis=1)

        print('reconstructing COR-batch')
        #self.recon_stack = tomopy.recon(extended_sinos_vol, new_list, center=self.batch_CORs,
        #                                algorithm=self.algorithm_list.currentText(),
        #                                filter_name=self.filter_list.currentText())

        if self.algorithm_list.currentText() == 'FBP_CUDA':
            options = {'proj_type': 'cuda', 'method': 'FBP_CUDA'}
            self.recon_stack = tomopy.recon(extended_sinos_vol, new_list, center=self.batch_CORs, algorithm=tomopy.astra,
                                  options=options, nchunk=1)
        else:
            self.recon_stack = tomopy.recon(extended_sinos_vol, new_list, center=numpy.array(self.batch_CORs, dtype='float32'),
                                  algorithm=self.algorithm_list.currentText(),
                                  filter_name=self.filter_list.currentText(),nchunk=1)





        # self.recon_stack = tomopy.circ_mask(self.recon_stack, axis=0, ratio=1.0)

        self.COR_batch_Offset_Angle = self.Offset_Angle.value()
        self.batch_settings_in_ram = self.batch_settings()

        print('reconstruction of COR-batch is done')

        # ungrey the buttons for further use of the program
        self.buttons_activate_load()
        self.buttons_activate_reco()
        self.buttons_activate_crop_volume()
        self.buttons_activate_reco_all()
        self.pushReconstruct.setText('Test')
        self.pushReconstruct_all.setText('Reconstruct\n Volume')

        self.check_batch_CORs()

    def add_ruler(self):
        f = h5py.File(self.path_klick, 'r')
        if '/entry/instrument/NDAttributes/CT_Piezo_X45' in f:
            self.piezo_45_proxy = f['/entry/instrument/NDAttributes/CT_Piezo_X45']
            print('self.piezo_45_proxy: ', self.piezo_45_proxy[0], self.piezo_45_proxy[-1],
                  round(1000 * self.piezo_45_proxy[-1]))
            self.piezo_135_proxy = f['/entry/instrument/NDAttributes/CT_Piezo_Y45']
            print('self.piezo_135_proxy: ', self.piezo_135_proxy[0], self.piezo_135_proxy[-1],
                  round(1000 * self.piezo_135_proxy[-1]))
        else:
            self.piezo_45_proxy = (0, 0)
            self.piezo_135_proxy = (0, 0)

        # draws a circle with the detector size as diameter
        cv2.circle(self.slice, (round(self.slice.shape[1] / 2), round(self.slice.shape[1] / 2)), 1280, (255, 255, 255),
                   4)

        if self.grid_micrometer.isChecked() == True:
            print(self.pixel_size.value())
            # add ruler +X
            for r in range(round(self.slice.shape[1] * self.pixel_size.value() / 2),
                           round(self.slice.shape[1] * self.pixel_size.value()),
                           round(self.spinBox_ruler_grid.value())):
                cv2.line(self.slice, (round(r / self.pixel_size.value()), 0),
                         (round(r / self.pixel_size.value()), self.slice.shape[0]), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round(1000 * self.piezo_45_proxy[-1] / 5) * 5 + round(r / 5) * 5 - round(
                    self.slice.shape[1] * (self.pixel_size.value() / 10)) * 5),
                            (round(r / self.pixel_size.value()) + 20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.750,
                            (65535, 65535, 65535), thickness=2)

            # add ruler -X
            for r in range(round(self.slice.shape[1] * self.pixel_size.value() / 2), 0,
                           -round(self.spinBox_ruler_grid.value())):
                cv2.line(self.slice, (round(r / self.pixel_size.value()), 0),
                         (round(r / self.pixel_size.value()), self.slice.shape[0]), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round(1000 * self.piezo_45_proxy[-1] / 5) * 5 + round(
                    r / 5) * 5 - round(self.slice.shape[1] * (self.pixel_size.value() / 10)) * 5),
                            (round(r / self.pixel_size.value()) + 20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.750,
                            (65535, 65535, 65535), thickness=2)

            # add ruler +Y
            for r in range(round(self.slice.shape[1] * self.pixel_size.value() / 2),
                           round(self.slice.shape[1] * self.pixel_size.value()),
                           round(self.spinBox_ruler_grid.value())):
                cv2.line(self.slice, (0, round(r / self.pixel_size.value())),
                         (self.slice.shape[1], round(r / self.pixel_size.value())), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round(1000 * self.piezo_135_proxy[-1] / 5) * 5 + round(
                    r / 5) * 5 - round(self.slice.shape[1] * (self.pixel_size.value() / 10)) * 5),
                            (20, round(r / self.pixel_size.value()) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.750,
                            (65535, 65535, 65535), thickness=2)

            # add ruler -Y
            for r in range(round(self.slice.shape[1] * self.pixel_size.value() / 2), 0,
                           -round(self.spinBox_ruler_grid.value())):
                cv2.line(self.slice, (0, round(r / self.pixel_size.value())),
                         (self.slice.shape[1], round(r / self.pixel_size.value())), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round(1000 * self.piezo_135_proxy[-1] / 5) * 5 + round(
                    r / 5) * 5 - round(self.slice.shape[1] * (self.pixel_size.value() / 10)) * 5),
                            (20, round(r / self.pixel_size.value()) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.750,
                            (65535, 65535, 65535), thickness=2)

        if self.grid_pixel.isChecked() == True:

            # add ruler +X
            for r in range(round(self.slice.shape[1] / 2), self.slice.shape[1], round(self.spinBox_pixel_grid.value())):
                cv2.line(self.slice, (r, 0), (r, self.slice.shape[1]), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round((r - (self.slice.shape[1] / 2)) / 5) * 5), (r + 20, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.750, (65535, 65535, 65535), thickness=2)

            # add ruler -X
            for r in range(round(self.slice.shape[1] / 2), 0, -round(self.spinBox_pixel_grid.value())):
                # print(r)
                cv2.line(self.slice, (r, 0), (r, self.slice.shape[1]), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round((r - (self.slice.shape[1] / 2)) / 5) * 5), (r + 20, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.750, (65535, 65535, 65535), thickness=2)

            # add ruler +Y
            for r in range(round(self.slice.shape[1] / 2), self.slice.shape[1], round(self.spinBox_pixel_grid.value())):
                cv2.line(self.slice, (0, r), (self.slice.shape[1], r), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round((r - (self.slice.shape[1] / 2)) / 5) * 5), (20, r + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.750, (65535, 65535, 65535), thickness=2)

            # add ruler -Y
            for r in range(round(self.slice.shape[1] / 2), 0, -round(self.spinBox_pixel_grid.value())):
                cv2.line(self.slice, (0, r), (self.slice.shape[1], r), (65535, 65535, 65535), 4)
                cv2.putText(self.slice, str(round((r - (self.slice.shape[1] / 2)) / 5) * 5), (20, r + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.750, (65535, 65535, 65535), thickness=2)

    def reconstruct_all(self):
        # grey out the buttons while program is busy
        self.buttons_deactivate_all()
        self.pushReconstruct.setText('Busy')
        self.pushReconstruct_all.setText('Busy\n')

        self.progressBar.setValue(0)
        QtCore.QCoreApplication.processEvents()

        QtWidgets.QApplication.processEvents()
        print('def reconstruct complete volume')

        # ask for the output path and create it
        self.path_out_reconstructed_ask = QtWidgets.QFileDialog.getExistingDirectory(self,
                                                                                     'Select folder for reconstructions.',
                                                                                     self.path_klick)

        self.folder_name = self.last_folder

        # create a folder when saving reconstructed volume as tif-files
        if self.save_tiff.isChecked() == True:
            self.path_out_reconstructed_full = self.path_out_reconstructed_ask + self.sample_folder_name + self.folder_name + '_reco'
        if self.save_hdf5.isChecked() == True:
            self.path_out_reconstructed_full = self.path_out_reconstructed_ask + self.sample_folder_name

        os.makedirs(self.path_out_reconstructed_full, exist_ok=True)
        print('self.path_out_reconstructed_full', self.path_out_reconstructed_full)

        # determine how far to extend field of view (FOV), 0.0 no extension, 0.5 half extension, 1.0 full extension to both sides (for off center 360 degree scans!!!)
        self.extend_FOV = (2 * (abs(self.COR.value() - self.Norm.shape[1] / 2)) / (self.Norm.shape[1])) + 0.15
        print('extend_FOV ', self.extend_FOV)

        # check if 180° or 360°-scan
        if self.number_of_projections * self.speed_W.value() >= 270:
            self.number_of_used_projections = round(360 / self.speed_W.value())
        else:
            # print('smaller than 3/2 Pi')
            self.number_of_used_projections = round(180 / self.speed_W.value())
        print('number of used projections', self.number_of_used_projections)

        # create list with projection angles
        new_list = (numpy.arange(
            self.number_of_used_projections) * self.speed_W.value() + self.Offset_Angle.value()) * math.pi / 180
        print(new_list.shape)

        # save parameters in csv-file
        file_name_parameter = self.path_out_reconstructed_full + self.folder_name + '_parameter.csv'
        print(file_name_parameter)
        with open(file_name_parameter, mode='w', newline='') as parameter_file:
            csv_writer = csv.writer(parameter_file, delimiter='\t', quotechar=' ')
            csv_writer.writerow(['Path input                    ', self.path_in, ' '])
            csv_writer.writerow(['Path output                   ', self.path_out_reconstructed_full, ' '])
            csv_writer.writerow(['Number of used projections    ', str(self.number_of_used_projections), ' '])
            csv_writer.writerow(['Center of rotation            ', str(self.COR.value()), ' '])
            csv_writer.writerow(['Center of rotation_roll       ', str(self.COR_roll.value()), ' '])
            csv_writer.writerow(['Dark field value              ', str(self.spinBox_DF.value()), ' '])
            csv_writer.writerow(['Back illumination value       ', str(self.spinBox_back_illumination.value()), ' '])
            csv_writer.writerow(['Ring handling radius          ', str(self.spinBox_ringradius.value()), ' '])
            csv_writer.writerow(['algotom stripes (snr,la,sm)   ', str(self.stripe_settings()), ' '])
            csv_writer.writerow(['Rotation offset               ', str(self.Offset_Angle.value()), ' '])
            csv_writer.writerow(['Rotation speed [°/image]      ', str(self.speed_W.value()), ' '])
            csv_writer.writerow(['Phase retrieval               ', str(self.checkBox_phase_2.isChecked()), ' '])
            csv_writer.writerow(['Phase retrieval distance      ', str(self.doubleSpinBox_distance_2.value()), ' '])
            csv_writer.writerow(['Phase retrieval energy        ', str(self.doubleSpinBox_Energy_2.value()), ' '])
            csv_writer.writerow(['Phase retrieval alpha         ', str(self.doubleSpinBox_alpha_2.value()), ' '])
            csv_writer.writerow(
                ['16-bit                        ', str(self.radioButton_16bit_integer.isChecked()), ' '])
            csv_writer.writerow(['16-bit integer low            ', str(self.int_low.value()), ' '])
            csv_writer.writerow(['16-bit integer high           ', str(self.int_high.value()), ' '])
            csv_writer.writerow(['Reconstruction algorithm      ', self.algorithm_list.currentText(), ' '])
            csv_writer.writerow(['Reconstruction filter         ', self.filter_list.currentText(), ' '])
            csv_writer.writerow(['Software Version              ', version, ' '])
            csv_writer.writerow(['binning                       ', '1x1x1', ' '])

        # divide volume into blocks and reconstruct them one by one in order to save RAM
        # self.vol_proxy_crop = self.vol_proxy[:,self.spinBox_first.value():self.spinBox_last.value(),:]
        start_time_allblocks = time.time()
        # first/last slice are both included; the last block is shortened instead of running past 'last'
        volume_stop = self.spinBox_last.value() + 1
        number_of_blocks = math.ceil((volume_stop - self.spinBox_first.value()) / self.block_size)
        use_phase = self.checkBox_phase_2.isChecked()
        i = 0
        while i < number_of_blocks:

            start_time_block = time.time()
            start_time = time.time()
            print(' ')
            print('Reconstructing block', i + 1, 'of', number_of_blocks)
            start_idx = i * self.block_size + self.spinBox_first.value()
            end_idx = min((i + 1) * self.block_size + self.spinBox_first.value(), volume_stop)

            # phase retrieval mixes neighbouring rows: filter the block with a margin
            # above/below and crop it again, otherwise every block edge shows a seam
            margin_start = max(0, start_idx - PHASE_ROW_MARGIN) if use_phase else start_idx
            margin_stop = min(self.vol_proxy.shape[1], end_idx + PHASE_ROW_MARGIN) if use_phase else end_idx

            # dark/flat normalisation (flats before, or before and after), stripes, ring handling
            self.Norm_vol = self.normalize_rows(margin_start, margin_stop)
            end_time = time.time()
            print("Normalization/stripe/ring duration: {:.3f} seconds".format(end_time - start_time))

            extended_sinos = self.Norm_vol[self.last_zero_proj: min(
                self.last_zero_proj + self.number_of_used_projections, self.Norm_vol.shape[0]), :, :]

            # apply phase retrieval if desired (on transmission, before padding and -log)
            if use_phase:
                start_time = time.time()
                extended_sinos = self.phase_retrieval(extended_sinos)
                end_time = time.time()
                print("Phase retrieval duration: {:.3f} seconds".format(end_time - start_time))
            extended_sinos = extended_sinos[:, start_idx - margin_start: end_idx - margin_start, :]
            del self.Norm_vol

            start_time = time.time()
            # extend data, take logarithm, remove NaN-values
            extended_sinos = tomopy.misc.morph.pad(extended_sinos, axis=2,
                                                   npad=round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size),
                                                   mode='edge')
            extended_sinos = tomopy.minus_log(extended_sinos)
            extended_sinos = numpy.nan_to_num(extended_sinos, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
            end_time = time.time()
            print("Pad/log/NaN duration: {:.3f} seconds".format(end_time - start_time))

            # create list with COR-positions, one per slice: COR roll applies to each absolute slice index
            slice_indices = numpy.arange(start_idx, end_idx, dtype=numpy.float32)
            self.center_list = (self.COR.value() + self.COR_roll.value() * slice_indices
                                + round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size)).astype(numpy.float32)
            # gridrec uses one COR per chunk, so with COR roll every slice gets its own chunk
            recon_nchunk = 1 if self.COR_roll.value() != 0 else None

            print('extended_sinos.shape', extended_sinos.shape)
            print('new_list.shape', new_list.shape)

            start_time = time.time()
            # reconstruct
            if self.algorithm_list.currentText() == 'FBP_CUDA':
                options = {'proj_type': 'cuda', 'method': 'FBP_CUDA'}
                slices = tomopy.recon(extended_sinos, new_list[:extended_sinos.shape[0]], center=self.center_list,
                                      algorithm=tomopy.astra, options=options, nchunk=recon_nchunk)
            else:
                slices = tomopy.recon(extended_sinos, new_list[:extended_sinos.shape[0]], center=self.center_list,
                                      algorithm=self.algorithm_list.currentText(),
                                      filter_name=self.filter_list.currentText(), nchunk=recon_nchunk)
            end_time = time.time()
            print("reconstruction duration: {:.3f} seconds".format(end_time - start_time))

            start_time = time.time()
            # scale with pixel size to attenuation coefficients
            scale_factor = 10000.0 * (1.0 / self.pixel_size.value())
            # slices = slices * scale_factor

            end_time = time.time()
            print("scaling for attenuation coefficient; duration: {:.3f} seconds".format(end_time - start_time))

            start_time = time.time()
            if self.comboBox_180_360.currentText() == '180 - axis centered':
                offset = round(self.extend_FOV_fixed_ImageJ_Stream * self.full_size)
            else:
                offset = round((self.extend_FOV_fixed_ImageJ_Stream - 1) * self.full_size)
            slices = slices[:, offset:-offset, offset:-offset]

            # slices = slices[:, round(self.extend_FOV * self.full_size /2): -round(self.extend_FOV * self.full_size /2), round(self.extend_FOV * self.full_size /2): -round(self.extend_FOV * self.full_size /2)]
            slices = tomopy.circ_mask(slices, axis=0, ratio=1.0)
            end_time = time.time()
            print("crop and circ mask; duration: {:.3f} seconds".format(end_time - start_time))

            start_time = time.time()
            (spinBox_top, spinBox_bottom, spinBox_left, spinBox_right) = (self.spinBox_top.value(),
                                                                          self.spinBox_bottom.value(),
                                                                          self.spinBox_left.value(),
                                                                          self.spinBox_right.value())
            if any(v != 0 for v in (spinBox_top, spinBox_bottom, spinBox_left, spinBox_right)):
                slices = slices[
                    :, spinBox_top: slices.shape[1] - spinBox_bottom, spinBox_left: slices.shape[2] - spinBox_right]
            end_time = time.time()
            print("user crop; duration: {:.3f} seconds".format(end_time - start_time))

            start_time = time.time()
            int_low_val = self.int_low.value()
            int_high_val = self.int_high.value()

            range_val = int_high_val - int_low_val

            if self.radioButton_16bit_integer.isChecked():
                inv_range = 65535.0 / range_val  # ← einmalige Division
                slices_save = numpy.clip((slices * scale_factor - int_low_val) * inv_range, 0, 65535).astype(
                    numpy.uint16)

                # slices_save = ima3.astype(numpy.uint16)

            elif self.radioButton_32bit_float.isChecked():
                slices_save = slices * scale_factor

            # print('Reconstructed Volume is', slices_save.shape)
            end_time = time.time()
            print("16-bit conversion; duration: {:.3f} seconds".format(end_time - start_time))

            # save data
            if self.save_tiff.isChecked() == True:

                start_time = time.time()
                for a in range(min(self.block_size, slices_save.shape[0])):
                    # print('Writing Reconstructed Slices:', str(a + self.crop_offset + i * self.block_size).zfill(4))
                    img = Image.fromarray(slices_save[a, :, :])
                    img.save(self.path_out_reconstructed_full + self.namepart + '_' + str(
                        a + self.crop_offset + i * self.block_size).zfill(4) + '.tif')
                self.progressBar.setValue(int((a + (i * self.block_size)) * 100 / (self.spinBox_last.value() - self.spinBox_first.value())))
                QtCore.QCoreApplication.processEvents()
                time.sleep(0.02)
                end_time = time.time()
                print("saving tiff; duration: {:.3f} seconds".format(end_time - start_time))

            if self.save_hdf5.isChecked() == True:
                if i == 0:
                    # create an hdf5-file and write the first reconstructed block into it
                    print(self.path_klick)
                    with h5py.File(self.path_klick, 'r') as f1, h5py.File(
                            self.path_out_reconstructed_full + '/' + self.folder_name + '_reco' + '.h5', 'w') as f:
                        # f.create_dataset("Volume", data=slices_save, chunks = (1,self.hdf_chunking_y.value(),self.hdf_chunking_x.value()), maxshape=(min(slices_save.shape[0],self.spinBox_last.value()-self.spinBox_first.value()), slices_save.shape[1], slices_save.shape[2]))
                        self.hdf_chunking_size_x = math.ceil(slices_save.shape[2] / self.hdf_chunking_x.value())
                        self.hdf_chunking_size_y = math.ceil(slices_save.shape[1] / self.hdf_chunking_y.value())
                        f.create_dataset("Volume", dtype=slices_save.dtype, data=slices_save,
                                         chunks=(min(self.block_size, slices_save.shape[0]), self.hdf_chunking_size_y, self.hdf_chunking_size_x),
                                         maxshape=(None, slices_save.shape[1], slices_save.shape[2]))
                        f.create_group('/raw_data/instrument')
                        f1.copy('/entry/instrument/NDAttributes', f['/raw_data/instrument'])
                        f1.copy('/entry/instrument/performance', f['/raw_data/instrument'])

                else:
                    # write the subsequent blocks into the hdf5-file
                    self.progressBar.setValue(int((i * self.block_size) * 100 / (self.spinBox_last.value() - self.spinBox_first.value())))
                    QtCore.QCoreApplication.processEvents()
                    time.sleep(0.02)
                    with h5py.File(self.path_out_reconstructed_full + '/' + self.folder_name + '_reco' + '.h5', 'r+') as f:
                        vol_proxy_save = f['Volume']
                        append_start = vol_proxy_save.shape[0]
                        vol_proxy_save.resize((append_start + slices_save.shape[0]), axis=0)
                        vol_proxy_save[append_start:append_start + slices_save.shape[0], :, :] = slices_save
                        print(vol_proxy_save.dtype)
                        print('volume_proxy_save.shape', vol_proxy_save.shape)
            i = i + 1
            end_time_block = time.time()
            print("block duration: {:.3f} seconds".format(end_time_block - start_time_block))

        end_time_allblocks = time.time()
        print("All blocks duration: {:.3f} seconds".format(end_time_allblocks - start_time_allblocks))

        # set progress bar to 100%
        self.progressBar.setValue(100)
        QtCore.QCoreApplication.processEvents()
        time.sleep(0.02)

        # ungrey the buttons for further use of the program
        self.buttons_activate_load()
        self.buttons_activate_reco()
        self.buttons_activate_crop_volume()
        self.buttons_activate_reco_all()
        self.pushReconstruct.setText('Test')
        self.pushReconstruct_all.setText('Reconstruct\n Volume')
        print('Done!')


# no idea why we need this, but it wouldn't work without it ;-)
if __name__ == "__main__":
    import sys

    app = QtWidgets.QApplication(sys.argv)

    main = On_the_fly_CT_tester()
    main.show()
    sys.exit(app.exec_())

# end of code