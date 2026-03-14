"""TractographyTRX — 3D Slicer scripted module for loading TRX tractography files.

Supported color modes
---------------------
  Directional   Per-vertex RGB from |tangent| — no lookup table, pure VTK direct-color.
  Solid         Uniform color per group, chosen from an auto-cycling palette.
  DPS field     Any 1-D data-per-streamline field broadcast to vertices + LUT.
  DPV field     Any 1-D data-per-vertex field + LUT.

No SlicerDMRI is required.  All nodes are plain vtkMRMLModelNode.
Intersection dots in 2D slice views come from Slicer's built-in 2D model pipeline.
"""

import logging
import os

import numpy as np
import vtk
from vtk.util import numpy_support

import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
)
from slicer.util import VTKObservationMixin


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------

class TractographyTRX(ScriptedLoadableModule):

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "TractographyTRX"
        self.parent.categories = ["Tractography"]
        self.parent.dependencies = []
        self.parent.contributors = ["Matt Cieslak (University of Pennsylvania)"]
        self.parent.helpText = (
            "Load TRX tractography files (.trx) as Model nodes (no SlicerDMRI required). "
            "Supports directional RGB, solid-colour, and DPS/DPV scalar colour modes. "
            "Intersection dots appear in 2D slice views automatically."
        )
        self.parent.helpText += self.getDefaultModuleDocumentationLink()
        self.parent.acknowledgementText = (
            "Uses trx-python (https://github.com/tee-ar-ex/trx-python)."
        )


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------

class TractographyTRXWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):

    # Built-in Slicer colour table node IDs (subset, checked at runtime)
    _COLORMAPS = [
        ("Viridis",           "vtkMRMLColorTableNodeViridis"),
        ("ColdToHotRainbow",  "vtkMRMLColorTableNodeColdToHotRainbow"),
        ("Rainbow",           "vtkMRMLColorTableNodeRainbow"),
        ("Heat",              "vtkMRMLColorTableNodeHeat"),
        ("Plasma",            "vtkMRMLColorTableNodePlasma"),
        ("Magma",             "vtkMRMLColorTableNodeMagma"),
    ]

    SLICE_NODES = {
        "vtkMRMLSliceNodeRed":    "Red (axial)",
        "vtkMRMLSliceNodeYellow": "Yellow (coronal)",
        "vtkMRMLSliceNodeGreen":  "Green (sagittal)",
    }

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self._debounceTimer = None
        self._sliceObserverTag = None
        self._observedSliceNode = None
        self._groupWidgets = {}   # nodeID → (colorBtn, visCheck)

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        import ctk, qt

        # ── Load ──────────────────────────────────────────────────────────
        ioBox = ctk.ctkCollapsibleButton()
        ioBox.text = "Load TRX file"
        self.layout.addWidget(ioBox)
        ioForm = qt.QFormLayout(ioBox)

        self.filePathSelector = ctk.ctkPathLineEdit()
        self.filePathSelector.filters = ctk.ctkPathLineEdit.Files
        self.filePathSelector.nameFilters = ["TRX tractography (*.trx)"]
        ioForm.addRow("TRX file:", self.filePathSelector)

        self.loadButton = qt.QPushButton("Load")
        self.loadButton.enabled = False
        ioForm.addRow(self.loadButton)
        self.loadStatusLabel = qt.QLabel("")
        ioForm.addRow(self.loadStatusLabel)

        # ── Visualisation ─────────────────────────────────────────────────
        vizBox = ctk.ctkCollapsibleButton()
        vizBox.text = "Bundle groups"
        vizBox.collapsed = False
        self.layout.addWidget(vizBox)
        vizVLayout = qt.QVBoxLayout(vizBox)

        # Color mode row
        modeRow = qt.QHBoxLayout()
        modeRow.addWidget(qt.QLabel("Color mode:"))
        self.colorModeCombo = qt.QComboBox()
        self.colorModeCombo.addItem("Directional (orientation RGB)", "directional")
        self.colorModeCombo.addItem("Solid (per-group)",             "solid")
        modeRow.addWidget(self.colorModeCombo)
        vizVLayout.addLayout(modeRow)

        # Colormap row (only shown for DPS/DPV modes)
        self.colormapWidget = qt.QWidget()
        cmRow = qt.QHBoxLayout(self.colormapWidget)
        cmRow.setContentsMargins(0, 0, 0, 0)
        cmRow.addWidget(qt.QLabel("Colormap:"))
        self.colormapCombo = qt.QComboBox()
        for label, nodeID in self._COLORMAPS:
            if slicer.mrmlScene.GetNodeByID(nodeID) is not None:
                self.colormapCombo.addItem(label, nodeID)
        # Fallback: if none found, add ColdToHotRainbow unconditionally
        if self.colormapCombo.count == 0:
            self.colormapCombo.addItem(
                "ColdToHotRainbow", "vtkMRMLColorTableNodeColdToHotRainbow"
            )
        cmRow.addWidget(self.colormapCombo)
        self.colormapWidget.setVisible(False)
        vizVLayout.addWidget(self.colormapWidget)

        # 2D intersection toggle (off by default — VTK plane-cut on every scroll is expensive)
        intersect2DRow = qt.QHBoxLayout()
        self.show2DCheck = qt.QCheckBox("Show 2D slice intersections")
        self.show2DCheck.setChecked(False)
        self.show2DCheck.toolTip = (
            "When enabled, streamlines appear as dots in 2D slice views. "
            "Disable for large datasets to prevent slowdowns when scrolling slices."
        )
        intersect2DRow.addWidget(self.show2DCheck)
        vizVLayout.addLayout(intersect2DRow)

        # Group table
        self.groupTable = qt.QTableWidget(0, 3)
        self.groupTable.setHorizontalHeaderLabels(["Group", "Color", "Visible"])
        hh = self.groupTable.horizontalHeader()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(0, qt.QHeaderView.Stretch)
        hh.setSectionResizeMode(1, qt.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, qt.QHeaderView.ResizeToContents)
        self.groupTable.verticalHeader().setVisible(False)
        self.groupTable.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.groupTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        vizVLayout.addWidget(self.groupTable)

        # ── Slab filter ────────────────────────────────────────────────────
        slabBox = ctk.ctkCollapsibleButton()
        slabBox.text = "Live slab filter (3D)"
        slabBox.collapsed = True
        self.layout.addWidget(slabBox)
        slabForm = qt.QFormLayout(slabBox)

        self.sliceCombo = qt.QComboBox()
        for nodeID, label in self.SLICE_NODES.items():
            self.sliceCombo.addItem(label, nodeID)
        slabForm.addRow("Slice plane:", self.sliceCombo)

        self.thicknessSlider = ctk.ctkSliderWidget()
        self.thicknessSlider.singleStep = 0.5
        self.thicknessSlider.minimum   = 0.5
        self.thicknessSlider.maximum   = 50.0
        self.thicknessSlider.value     = 2.0
        self.thicknessSlider.suffix    = " mm"
        slabForm.addRow("Slab thickness:", self.thicknessSlider)

        self.filterToggle = qt.QPushButton("Enable slab filter")
        self.filterToggle.setCheckable(True)
        slabForm.addRow(self.filterToggle)

        self.filterStatusLabel = qt.QLabel("")
        slabForm.addRow(self.filterStatusLabel)

        self.layout.addStretch(1)

        # Debounce timer for slab filter
        self._debounceTimer = qt.QTimer()
        self._debounceTimer.setSingleShot(True)
        self._debounceTimer.setInterval(50)
        self._debounceTimer.connect("timeout()", self._applySlabFilter)

        # Connections
        self.filePathSelector.connect("currentPathChanged(QString)", self._onPathChanged)
        self.loadButton.connect("clicked(bool)", self._onLoadClicked)
        self.colorModeCombo.connect("currentIndexChanged(int)", self._onColorModeChanged)
        self.colormapCombo.connect("currentIndexChanged(int)", self._onColormapChanged)
        self.filterToggle.connect("toggled(bool)", self._onFilterToggled)
        self.sliceCombo.connect("currentIndexChanged(int)", self._onSliceChanged)
        self.thicknessSlider.connect(
            "valueChanged(double)", lambda v: self._debounceTimer.start()
        )
        self.show2DCheck.connect("toggled(bool)", self._onShow2DToggled)

        self.logic = TractographyTRXLogic()

        # Scene observer: detect nodes loaded by the file reader (drag-and-drop).
        # EndBatchProcessEvent fires after StartState/EndState wrapping loadTRX.
        self.addObserver(
            slicer.mrmlScene,
            slicer.vtkMRMLScene.EndBatchProcessEvent,
            self._onSceneBatchProcessEnd,
        )

    def cleanup(self):
        self._detachSliceObserver()
        self.removeObservers()

    # ── Load ───────────────────────────────────────────────────────────────

    def _onPathChanged(self, path):
        self.loadButton.enabled = bool(path and os.path.isfile(path))

    def _onLoadClicked(self):
        path = self.filePathSelector.currentPath
        try:
            nodes = self.logic.loadTRX(path)
            self.loadStatusLabel.text = f"Loaded {len(nodes)} group(s)."
            self._populateGroupTable(nodes)
            self._refreshScalarFieldItems()
            # Apply current color mode to newly loaded nodes
            self._applyColorMode()
        except Exception as exc:
            slicer.util.errorDisplay(f"Failed to load {path}:\n{exc}")
            self.loadStatusLabel.text = "Load failed."

    # ── 2D intersections ───────────────────────────────────────────────────

    def _onShow2DToggled(self, checked):
        for nodeID in self.logic.trackedNodeIDs():
            node = slicer.mrmlScene.GetNodeByID(nodeID)
            if node:
                dn = node.GetDisplayNode()
                if dn:
                    dn.SetVisibility2D(checked)

    # ── Scene observer (drag-and-drop / file reader) ────────────────────────

    def _onSceneBatchProcessEnd(self, _caller=None, _event=None):
        """Populate the groups table for nodes loaded outside the widget (e.g. drag-and-drop)."""
        existing_ids = set(self._groupWidgets.keys())
        new_nodes = []
        col = slicer.mrmlScene.GetNodesByClass("vtkMRMLModelNode")
        col.InitTraversal()
        node = col.GetNextItemAsObject()
        while node:
            if (node.GetAttribute("TractographyTRX.group") == "1"
                    and node.GetID() not in existing_ids):
                new_nodes.append(node)
            node = col.GetNextItemAsObject()
        if new_nodes:
            self._populateGroupTable(new_nodes)
            self._refreshScalarFieldItems()

    # ── Group table ────────────────────────────────────────────────────────

    def _populateGroupTable(self, nodes):
        import qt

        # Lightweight item-based approach: no per-row QWidget allocations.
        # Color is shown as the item's background; double-click opens color dialog.
        # Visibility uses Qt.ItemIsUserCheckable on the item itself.
        self.groupTable.setUpdatesEnabled(False)
        self.groupTable.setSortingEnabled(False)
        isSolid = (self.colorModeCombo.currentData == "solid")

        for node in nodes:
            nid = node.GetID()
            row = self.groupTable.rowCount
            self.groupTable.insertRow(row)

            # Col 0 — name
            nameItem = qt.QTableWidgetItem(node.GetName())
            nameItem.setData(qt.Qt.UserRole, nid)   # stash nodeID for event handlers
            nameItem.setFlags(qt.Qt.ItemIsEnabled)
            self.groupTable.setItem(row, 0, nameItem)

            # Col 1 — colour swatch (background); double-click → color dialog
            dn = node.GetDisplayNode()
            if dn:
                c = dn.GetColor()
                qc = qt.QColor(int(c[0]*255), int(c[1]*255), int(c[2]*255))
            else:
                qc = qt.QColor(200, 200, 60)
            colorItem = qt.QTableWidgetItem()
            colorItem.setBackground(qt.QBrush(qc))
            colorItem.setData(qt.Qt.UserRole, nid)
            flags = qt.Qt.ItemIsEnabled if isSolid else qt.Qt.NoItemFlags
            colorItem.setFlags(flags)
            self.groupTable.setItem(row, 1, colorItem)

            # Col 2 — checkable visibility item
            visItem = qt.QTableWidgetItem()
            visItem.setFlags(qt.Qt.ItemIsEnabled | qt.Qt.ItemIsUserCheckable)
            visItem.setCheckState(qt.Qt.Checked)
            visItem.setData(qt.Qt.UserRole, nid)
            self.groupTable.setItem(row, 2, visItem)

            self._groupWidgets[nid] = (colorItem, visItem)

        self.groupTable.setUpdatesEnabled(True)

        # Wire up interactions once, not per-row
        if not getattr(self, "_tableSignalsConnected", False):
            self.groupTable.itemDoubleClicked.connect(self._onTableItemDoubleClicked)
            self.groupTable.itemChanged.connect(self._onTableItemChanged)
            self._tableSignalsConnected = True

    def _onTableItemDoubleClicked(self, item):
        """Open colour dialog when the colour-swatch column is double-clicked."""
        import qt
        if item.column() != 1:
            return
        nodeID = item.data(qt.Qt.UserRole)
        if not nodeID:
            return
        node = slicer.mrmlScene.GetNodeByID(nodeID)
        if node is None:
            return
        dn = node.GetDisplayNode()
        if dn is None:
            return
        c = dn.GetColor()
        chosen = qt.QColorDialog.getColor(
            qt.QColor(int(c[0]*255), int(c[1]*255), int(c[2]*255)),
            None, f"Color for {node.GetName()}"
        )
        if not chosen.isValid():
            return
        dn.SetColor(chosen.redF(), chosen.greenF(), chosen.blueF())
        item.setBackground(qt.QBrush(chosen))

    def _onTableItemChanged(self, item):
        """Handle visibility checkbox toggle."""
        import qt
        if item.column() != 2:
            return
        nodeID = item.data(qt.Qt.UserRole)
        if not nodeID:
            return
        node = slicer.mrmlScene.GetNodeByID(nodeID)
        if node:
            node.SetDisplayVisibility(item.checkState() == qt.Qt.Checked)

    # ── Color mode ─────────────────────────────────────────────────────────

    def _refreshScalarFieldItems(self):
        """Add DPS/DPV field entries to the color mode combo from all loaded nodes."""
        import qt
        existing = {self.colorModeCombo.itemData(i)
                    for i in range(self.colorModeCombo.count)}
        # Collect field names across all tracked nodes
        dps_fields, dpv_fields = set(), set()
        for nodeID in self.logic.trackedNodeIDs():
            fields = self.logic.getAvailableScalarFields(nodeID)
            dps_fields.update(fields["dps"])
            dpv_fields.update(fields["dpv"])

        for fname in sorted(dps_fields):
            key = f"dps:{fname}"
            if key not in existing:
                self.colorModeCombo.addItem(f"DPS — {fname}", key)

        for fname in sorted(dpv_fields):
            key = f"dpv:{fname}"
            if key not in existing:
                self.colorModeCombo.addItem(f"DPV — {fname}", key)

    def _onColorModeChanged(self, _index):
        mode = self.colorModeCombo.currentData or ""
        is_scalar = mode.startswith("dps:") or mode.startswith("dpv:")
        self.colormapWidget.setVisible(is_scalar)
        import qt
        isSolid = (mode == "solid")
        for _nid, (colorItem, _visItem) in self._groupWidgets.items():
            colorItem.setFlags(
                qt.Qt.ItemIsEnabled if isSolid else qt.Qt.NoItemFlags
            )
        self._applyColorMode()

    def _onColormapChanged(self, _index):
        mode = self.colorModeCombo.currentData or ""
        if mode.startswith("dps:") or mode.startswith("dpv:"):
            self._applyColorMode()

    def _applyColorMode(self):
        mode = self.colorModeCombo.currentData or "directional"
        colormap_id = self.colormapCombo.currentData or ""

        if mode == "directional":
            self.logic.setColorModeAll("directional")
        elif mode == "solid":
            self.logic.setColorModeAll("solid")
        elif mode.startswith("dps:"):
            field = mode[4:]
            self.logic.setColorModeAll("scalar", field_type="dps",
                                        field_name=field, colormap_id=colormap_id)
        elif mode.startswith("dpv:"):
            field = mode[4:]
            self.logic.setColorModeAll("scalar", field_type="dpv",
                                        field_name=field, colormap_id=colormap_id)

    # ── Slab filter ────────────────────────────────────────────────────────

    def _onFilterToggled(self, checked):
        if checked:
            self.filterToggle.setText("Disable slab filter")
            self._attachSliceObserver()
            self._applySlabFilter()
        else:
            self.filterToggle.setText("Enable slab filter")
            self._detachSliceObserver()
            self.logic.restoreAllFullPolydatas()
            self.filterStatusLabel.text = ""

    def _onSliceChanged(self, _):
        if self.filterToggle.checked:
            self._detachSliceObserver()
            self._attachSliceObserver()
            self._applySlabFilter()

    def _onSliceMoved(self, _caller=None, _event=None):
        self._debounceTimer.start()

    def _attachSliceObserver(self):
        sliceNode = slicer.mrmlScene.GetNodeByID(self.sliceCombo.currentData)
        if sliceNode is None:
            return
        self._observedSliceNode = sliceNode
        self._sliceObserverTag = sliceNode.AddObserver(
            vtk.vtkCommand.ModifiedEvent, self._onSliceMoved
        )

    def _detachSliceObserver(self):
        if self._observedSliceNode and self._sliceObserverTag is not None:
            self._observedSliceNode.RemoveObserver(self._sliceObserverTag)
        self._observedSliceNode = None
        self._sliceObserverTag = None

    def _applySlabFilter(self):
        sliceNodeID = self.sliceCombo.currentData
        thickness   = self.thicknessSlider.value
        mode        = self.colorModeCombo.currentData or "directional"
        colormap_id = self.colormapCombo.currentData or ""

        if mode.startswith("dps:"):
            field_type, field_name = "dps", mode[4:]
        elif mode.startswith("dpv:"):
            field_type, field_name = "dpv", mode[4:]
        else:
            field_type = field_name = None

        total = self.logic.applySlabFilterToAll(
            sliceNodeID, thickness, mode,
            field_type=field_type, field_name=field_name, colormap_id=colormap_id,
        )
        self.filterStatusLabel.text = f"{total} streamline(s) in slab."


# ---------------------------------------------------------------------------
# Logic
# ---------------------------------------------------------------------------

class TractographyTRXLogic(ScriptedLoadableModuleLogic):

    _DEFAULT_COLORS = [
        (0.86, 0.37, 0.34), (0.34, 0.62, 0.84), (0.40, 0.76, 0.45),
        (0.94, 0.76, 0.32), (0.67, 0.47, 0.78), (0.96, 0.56, 0.24),
        (0.38, 0.75, 0.74),
    ]
    _colorIndex = 0

    # Class-level dicts so all instances (widget logic + file-reader logic) share state.
    # This lets the widget's scene observer see nodes loaded via drag-and-drop.
    _nodeStreamlines: dict = {}
    _nodeFields: dict = {}
    _nodeMode: dict = {}

    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)

    # ── Public API ─────────────────────────────────────────────────────────

    def loadTRX(self, filePath: str, nodeNamePrefix: str = "") -> list:
        try:
            import trx.trx_file_memmap as tmm
        except ImportError as exc:
            raise RuntimeError(
                "trx-python is not installed. "
                "Run: slicer.util.pip_install('trx-python')"
            ) from exc

        logging.info(f"TractographyTRX: loading {filePath}")
        trx_obj = tmm.load(filePath)
        prefix  = nodeNamePrefix or os.path.splitext(os.path.basename(filePath))[0]
        nodes   = []

        # Pull the raw memmap arrays out once — avoids re-reading the zip per group
        raw_positions = np.asarray(trx_obj.streamlines._data,    dtype=np.float32)
        raw_offsets   = np.asarray(trx_obj.streamlines._offsets, dtype=np.int64)
        raw_lengths   = np.asarray(trx_obj.streamlines._lengths, dtype=np.int64)
        all_streamlines = [
            raw_positions[raw_offsets[i]: raw_offsets[i] + raw_lengths[i]]
            for i in range(len(raw_offsets))
        ]

        # Compute directional colors ONCE for all vertices, then slice per group.
        # This is the key win for files with many groups: O(M) instead of O(groups×M).
        all_dir_colors = self._computeAllDirectionalColors(
            raw_positions, raw_offsets, raw_lengths
        )

        # Pre-extract all DPS/DPV from the TrxFile so we only iterate once
        file_dps = self._extractDPS(trx_obj, len(all_streamlines))
        file_dpv = self._extractDPV(trx_obj)

        # Suppress per-node MRML scene events during bulk creation.
        slicer.mrmlScene.StartState(slicer.vtkMRMLScene.BatchProcessState)
        try:
            group_names = list(trx_obj.groups.keys())
            if group_names:
                for gname in group_names:
                    idx = trx_obj.groups[gname].astype(int)
                    sl  = [all_streamlines[i] for i in idx]
                    # Slice the precomputed color array for this group's vertices
                    grp_colors = np.vstack([
                        all_dir_colors[raw_offsets[i]: raw_offsets[i] + raw_lengths[i]]
                        for i in idx
                    ]) if len(idx) else np.empty((0, 3), dtype=np.uint8)
                    dps = {k: v[idx] for k, v in file_dps.items()}
                    dpv = {k: [v[i] for i in idx] for k, v in file_dpv.items()}
                    node = self._makeModelNode(sl, f"{prefix}.{gname}", dps, dpv,
                                               precomputed_colors=grp_colors)
                    nodes.append(node)
            else:
                node = self._makeModelNode(all_streamlines, prefix, file_dps, file_dpv,
                                           precomputed_colors=all_dir_colors)
                nodes.append(node)
        finally:
            slicer.mrmlScene.EndState(slicer.vtkMRMLScene.BatchProcessState)

        trx_obj.close()
        logging.info(f"TractographyTRX: created {len(nodes)} node(s)")

        # One deferred call to configure all directional mappers at once.
        self._scheduleBatchDirectScalarColoring([n.GetID() for n in nodes])
        return nodes

    def trackedNodeIDs(self):
        return list(self._nodeStreamlines.keys())

    def getAvailableScalarFields(self, nodeID: str) -> dict:
        fields = self._nodeFields.get(nodeID, {"dps": {}, "dpv": {}})
        return {"dps": list(fields["dps"]), "dpv": list(fields["dpv"])}

    def setColorModeAll(self, mode: str, field_type=None, field_name=None,
                        colormap_id=None):
        for nodeID in list(self._nodeStreamlines):
            node = slicer.mrmlScene.GetNodeByID(nodeID)
            if node is None:
                continue
            streamlines = self._nodeStreamlines[nodeID]
            scalars = self._buildScalars(
                nodeID, mode, field_type, field_name, range(len(streamlines))
            )
            node.SetAndObservePolyData(
                self._buildPolyData(streamlines, mode, scalars)
            )
            self._configureDisplayNode(node.GetDisplayNode(), mode,
                                       field_name, colormap_id)
            self._nodeMode[nodeID] = (mode, field_type, field_name, colormap_id)
        if mode == "directional":
            self._scheduleBatchDirectScalarColoring(list(self._nodeStreamlines.keys()))

    def applySlabFilterToAll(self, sliceNodeID: str, thickness: float, mode: str,
                             field_type=None, field_name=None,
                             colormap_id=None) -> int:
        origin, normal = self._getSlicePlane(sliceNodeID)
        if origin is None:
            return 0
        total = 0
        for nodeID, streamlines in self._nodeStreamlines.items():
            node = slicer.mrmlScene.GetNodeByID(nodeID)
            if node is None:
                continue
            kept_idx, kept_sl = self._filterBySlab(
                streamlines, origin, normal, thickness / 2.0
            )
            scalars = self._buildScalars(
                nodeID, mode, field_type, field_name, kept_idx
            )
            node.SetAndObservePolyData(self._buildPolyData(kept_sl, mode, scalars))
            total += len(kept_sl)
        return total

    def restoreAllFullPolydatas(self):
        for nodeID, streamlines in self._nodeStreamlines.items():
            node = slicer.mrmlScene.GetNodeByID(nodeID)
            if node is None:
                continue
            mode, field_type, field_name, colormap_id = \
                self._nodeMode.get(nodeID, ("directional", None, None, None))
            scalars = self._buildScalars(
                nodeID, mode, field_type, field_name, range(len(streamlines))
            )
            node.SetAndObservePolyData(
                self._buildPolyData(streamlines, mode, scalars)
            )

    # ── TRX field extraction ───────────────────────────────────────────────

    @staticmethod
    def _extractAllStreamlines(trx_obj) -> list:
        """Return streamlines as a list of (N_i, 3) float32 views into the memmap.

        Uses the underlying _data / _offsets / _lengths arrays directly to avoid
        iterating 100k times at the Python level and making per-streamline copies.
        """
        data    = np.asarray(trx_obj.streamlines._data,    dtype=np.float32)
        offsets = np.asarray(trx_obj.streamlines._offsets, dtype=np.int64)
        lengths = np.asarray(trx_obj.streamlines._lengths, dtype=np.int64)
        return [data[offsets[i]: offsets[i] + lengths[i]] for i in range(len(offsets))]

    @staticmethod
    def _extractDPS(trx_obj, n_streamlines: int) -> dict:
        """Return {field: (n_streamlines,) float32} for all 1-component DPS fields."""
        result = {}
        for key, arr in trx_obj.data_per_streamline.items():
            data = np.asarray(arr, dtype=np.float32)
            if data.ndim > 1:
                data = data[:, 0]
            if len(data) == n_streamlines:
                result[key] = data
        return result

    @staticmethod
    def _extractDPV(trx_obj) -> dict:
        """Return {field: list of (N_i,) float32} for all 1-component DPV fields."""
        result = {}
        for key, seq in trx_obj.data_per_vertex.items():
            per_streamline = []
            ok = True
            for sl_vals in seq:
                v = np.asarray(sl_vals, dtype=np.float32).ravel()
                if v.ndim == 1:
                    per_streamline.append(v)
                else:
                    ok = False
                    break
            if ok:
                result[key] = per_streamline
        return result

    # ── Scalar array construction ──────────────────────────────────────────

    def _buildScalars(self, nodeID: str, mode: str, field_type, field_name,
                      indices) -> "np.ndarray | None":
        """Build a (M,) float32 scalar array for the selected streamline subset."""
        if mode != "scalar" or field_type is None or field_name is None:
            return None
        fields = self._nodeFields.get(nodeID, {"dps": {}, "dpv": {}})
        indices = list(indices)
        if field_type == "dps":
            dps = fields["dps"].get(field_name)
            if dps is None:
                return None
            streamlines = self._nodeStreamlines[nodeID]
            return np.concatenate([
                np.full(len(streamlines[i]), dps[i], dtype=np.float32)
                for i in indices
            ])
        elif field_type == "dpv":
            dpv = fields["dpv"].get(field_name)
            if dpv is None:
                return None
            return np.concatenate([dpv[i].astype(np.float32) for i in indices])
        return None

    # ── Node creation ──────────────────────────────────────────────────────

    def _makeModelNode(self, streamlines: list, name: str, dps: dict, dpv: dict,
                       precomputed_colors=None):
        mode = "directional"
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
        node.SetAndObservePolyData(
            self._buildPolyData(streamlines, mode, None,
                                precomputed_colors=precomputed_colors)
        )

        dn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelDisplayNode")
        node.SetAndObserveDisplayNodeID(dn.GetID())

        r, g, b = self._DEFAULT_COLORS[
            TractographyTRXLogic._colorIndex % len(self._DEFAULT_COLORS)
        ]
        TractographyTRXLogic._colorIndex += 1
        dn.SetColor(r, g, b)
        dn.SetOpacity(1.0)
        dn.SetVisibility(True)
        dn.SetVisibility3D(True)
        dn.SetRepresentation(dn.WireframeRepresentation)
        dn.SetVisibility2D(False)    # off by default; widget checkbox enables per user request
        dn.SetSliceIntersectionThickness(2)
        self._configureDisplayNode(dn, mode, None, None)

        # Tag so the widget's scene observer can detect this node on drag-and-drop load.
        node.SetAttribute("TractographyTRX.group", "1")

        nodeID = node.GetID()
        self._nodeStreamlines[nodeID] = streamlines
        self._nodeFields[nodeID] = {"dps": dps, "dpv": dpv}
        self._nodeMode[nodeID] = (mode, None, None, None)
        # Directional coloring for single-node creation (e.g. drag-and-drop).
        # Batch loads go through _scheduleBatchDirectScalarColoring instead.
        return node

    # ── Display node configuration ─────────────────────────────────────────

    @staticmethod
    def _configureDisplayNode(dn, mode: str, field_name, colormap_id):
        if dn is None:
            return
        if mode == "directional":
            # SetActiveScalarName is required so Slicer knows which array to activate.
            # Slicer's model displayable manager forces ColorModeToMapScalars on the
            # mapper, which breaks direct-RGB.  _applyDirectScalarColoring() fixes that
            # after the actor exists (called via a deferred timer in _makeModelNode /
            # setColorModeAll).
            dn.SetScalarVisibility(True)
            dn.SetActiveScalarName("Direction")
        elif mode == "solid":
            dn.SetScalarVisibility(False)
        elif mode == "scalar":
            dn.SetScalarVisibility(True)
            if field_name:
                dn.SetActiveScalarName(field_name)
            try:
                dn.SetScalarRangeFlagFromString("UseDataScalarRange")
            except AttributeError:
                pass
            if colormap_id:
                dn.SetAndObserveColorNodeID(colormap_id)

    # ── Direct scalar coloring (bypasses Slicer's LUT pipeline) ───────────

    @staticmethod
    def _scheduleBatchDirectScalarColoring(nodeIDs: list):
        """One deferred call to configure mappers for all nodes in the batch."""
        import qt
        qt.QTimer.singleShot(
            400,
            lambda: [TractographyTRXLogic._applyDirectScalarColoring(nid)
                     for nid in nodeIDs],
        )

    @staticmethod
    def _applyDirectScalarColoring(nodeID: str):
        """Set ColorModeToDirectScalars on every VTK mapper rendering this node.

        Slicer's model displayable manager forces ColorModeToMapScalars, which treats
        the first component of the unsigned-char RGB array as a 1-D scalar and sends
        it through a lookup table (producing the "Bad table range: [0, -1]" warning and
        wrong colours).  We fix this by walking the renderer actor lists and overriding
        the colour mode on any mapper whose input is our polydata.

        VTK Python caches wrapper objects by C++ pointer, so ``mapper.GetInput() is pd``
        is a reliable identity test.
        """
        node = slicer.mrmlScene.GetNodeByID(nodeID)
        if node is None:
            return
        pd = node.GetPolyData()
        if pd is None:
            return

        lm = slicer.app.layoutManager()
        if lm is None:
            return

        configured = False
        for i in range(lm.threeDViewCount):
            rw = lm.threeDWidget(i).threeDView().renderWindow()
            renderers = rw.GetRenderers()
            renderers.InitTraversal()
            renderer = renderers.GetNextItem()
            while renderer:
                actors = renderer.GetActors()
                actors.InitTraversal()
                actor = actors.GetNextItem()
                while actor:
                    mapper = actor.GetMapper()
                    if mapper is not None:
                        try:
                            inp = mapper.GetInput()
                        except Exception:
                            inp = None
                        if inp is pd:
                            mapper.SetColorModeToDirectScalars()
                            mapper.SetScalarModeToUsePointData()
                            mapper.ScalarVisibilityOn()
                            configured = True
                    actor = actors.GetNextItem()
                renderer = renderers.GetNextItem()

        if not configured:
            # Actor not ready yet — retry once more after another short delay.
            import qt
            qt.QTimer.singleShot(
                500,
                lambda: TractographyTRXLogic._applyDirectScalarColoring(nodeID),
            )

    # ── Geometry ───────────────────────────────────────────────────────────

    @staticmethod
    def _getSlicePlane(sliceNodeID: str):
        sliceNode = slicer.mrmlScene.GetNodeByID(sliceNodeID)
        if sliceNode is None:
            return None, None
        m = sliceNode.GetSliceToRAS()
        normal = np.array([m.GetElement(i, 2) for i in range(3)], dtype=np.float64)
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-9:
            return None, None
        normal /= norm_len
        origin = np.array([m.GetElement(i, 3) for i in range(3)], dtype=np.float64)
        return origin, normal

    @staticmethod
    def _filterBySlab(streamlines, origin, normal, half_thickness):
        """Return (kept_indices, kept_streamlines)."""
        d_origin = float(np.dot(origin, normal))
        lo, hi = d_origin - half_thickness, d_origin + half_thickness
        kept_idx, kept_sl = [], []
        for i, sl in enumerate(streamlines):
            proj = sl @ normal
            if np.any((proj >= lo) & (proj <= hi)):
                kept_idx.append(i)
                kept_sl.append(sl)
        return kept_idx, kept_sl

    # ── PolyData construction ──────────────────────────────────────────────

    @staticmethod
    def _computeAllDirectionalColors(positions, offsets, lengths) -> np.ndarray:
        """Compute directional colors for ALL vertices in one pass.

        Works on the flat memmap arrays so the expensive numpy ops (norm, abs, scale)
        run once over all M vertices instead of once per group.  The per-streamline
        Python loop is only needed for the forward/backward boundary differences; the
        central differences and normalisation are fully vectorised.
        """
        M = len(positions)
        tangents = np.empty((M, 3), dtype=np.float32)

        # Central differences for all interior vertices at once
        # (boundaries are overwritten below)
        tangents[1:-1] = positions[2:] - positions[:-2]

        for i in range(len(offsets)):
            off, length = int(offsets[i]), int(lengths[i])
            if length < 2:
                tangents[off:off + length] = 0.0
                continue
            tangents[off]              = positions[off + 1] - positions[off]
            tangents[off + length - 1] = positions[off + length - 1] - positions[off + length - 2]

        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents /= np.where(norms < 1e-9, 1.0, norms)
        return (np.abs(tangents) * 255).astype(np.uint8)

    @staticmethod
    def _computeDirectionalColors(streamlines: list) -> np.ndarray:
        """(M, 3) uint8 array of per-vertex orientation colors for all vertices.

        Convention (standard neuroimaging / RAS coordinates):
            R = |tangent_x|  →  Left–Right
            G = |tangent_y|  →  Anterior–Posterior
            B = |tangent_z|  →  Superior–Inferior

        Tangents are computed by central differences (forward/backward at endpoints),
        then unit-normalised so that purely LR fibers → (255,0,0), purely AP → (0,255,0),
        purely IS → (0,0,255), and mixed directions get proportional RGB.
        """
        arrays = []
        for sl in streamlines:
            n = len(sl)
            if n < 2:
                arrays.append(np.zeros((n, 3), dtype=np.uint8))
                continue
            t = np.empty_like(sl)           # shape (N, 3)  [x=LR, y=AP, z=IS]
            t[0]    = sl[1]    - sl[0]      # forward diff at start
            t[1:-1] = sl[2:]   - sl[:-2]    # central diff
            t[-1]   = sl[-1]   - sl[-2]     # backward diff at end
            norms = np.linalg.norm(t, axis=1, keepdims=True)
            t /= np.where(norms < 1e-9, 1.0, norms)
            # |x| → R,  |y| → G,  |z| → B
            arrays.append((np.abs(t) * 255).astype(np.uint8))
        return np.ascontiguousarray(np.vstack(arrays))

    @staticmethod
    def _buildPolyData(streamlines: list, mode: str,
                       scalars: "np.ndarray | None",
                       precomputed_colors: "np.ndarray | None" = None) -> vtk.vtkPolyData:
        """Build line-cell vtkPolyData; attach colour/scalar array based on mode."""
        polydata = vtk.vtkPolyData()
        valid = [sl for sl in streamlines if len(sl) >= 2]
        if not valid:
            polydata.SetPoints(vtk.vtkPoints())
            polydata.SetLines(vtk.vtkCellArray())
            return polydata

        # Points
        all_pts = np.vstack(valid).astype(np.float64)
        vtk_pts = vtk.vtkPoints()
        vtk_pts.SetData(numpy_support.numpy_to_vtk(all_pts, deep=True))

        # Cell connectivity
        lengths = [len(sl) for sl in valid]
        conn = np.empty(sum(lengths) + len(lengths), dtype=np.int64)
        off = pt_off = 0
        for length in lengths:
            conn[off] = length
            conn[off + 1: off + 1 + length] = np.arange(pt_off, pt_off + length)
            off += 1 + length
            pt_off += length

        cells = vtk.vtkCellArray()
        cells.SetCells(len(valid),
                       numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))

        polydata.SetPoints(vtk_pts)
        polydata.SetLines(cells)

        # Colour / scalar arrays
        if mode == "directional":
            if precomputed_colors is not None:
                colors = np.ascontiguousarray(precomputed_colors)
            else:
                colors = TractographyTRXLogic._computeDirectionalColors(valid)
            vtk_arr = numpy_support.numpy_to_vtk(colors, deep=True,
                                                  array_type=vtk.VTK_UNSIGNED_CHAR)
            vtk_arr.SetName("Direction")
            polydata.GetPointData().SetScalars(vtk_arr)

        elif mode == "scalar" and scalars is not None:
            vtk_arr = numpy_support.numpy_to_vtk(
                scalars.astype(np.float32), deep=True, array_type=vtk.VTK_FLOAT
            )
            vtk_arr.SetName("Scalar")
            polydata.GetPointData().SetScalars(vtk_arr)

        return polydata


# ---------------------------------------------------------------------------
# File reader
# ---------------------------------------------------------------------------

class TractographyTRXFileReader:

    def __init__(self, parent):
        self.parent = parent

    def description(self):  return "TRX Tractography"
    def fileType(self):     return "ModelFile"
    def extensions(self):   return ["TRX tractography (*.trx)"]

    def canLoadFile(self, filePath: str) -> bool:
        return filePath.lower().endswith(".trx")

    def load(self, properties: dict) -> bool:
        filePath = properties.get("fileName", "")
        if not filePath:
            return False
        try:
            import trx.trx_file_memmap  # noqa: F401
        except ImportError:
            if slicer.util.confirmYesNoDisplay(
                "The 'trx-python' package is required.\n"
                "Install it now in Slicer's Python environment?",
                windowTitle="Missing dependency: trx-python",
            ):
                slicer.util.pip_install("trx-python")
            else:
                return False
        try:
            logic = TractographyTRXLogic()
            nodes = logic.loadTRX(filePath)
            self.parent.loadedNodes = [n.GetID() for n in nodes]
            return True
        except Exception as exc:
            logging.exception(f"TractographyTRXFileReader: failed to load {filePath}")
            slicer.util.errorDisplay(
                f"Failed to load TRX file:\n{filePath}\n\n{type(exc).__name__}: {exc}",
                windowTitle="TractographyTRX load error",
            )
            return False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TractographyTRXTest(ScriptedLoadableModuleTest):

    def setUp(self):
        slicer.mrmlScene.Clear(0)

    def runTest(self):
        self.setUp()
        self.test_polyDataBuild()
        self.test_directionalColors()
        self.test_slabFilter()
        self.test_dpsScalars()

    def test_polyDataBuild(self):
        self.delayDisplay("test_polyDataBuild")
        sl = [np.array([[0,0,0],[1,1,1],[2,2,2]], dtype=np.float32),
              np.array([[0,0,1],[1,1,2],[2,2,3]], dtype=np.float32)]
        pd = TractographyTRXLogic._buildPolyData(sl, "solid", None)
        self.assertEqual(pd.GetNumberOfPoints(), 6)
        self.assertEqual(pd.GetNumberOfLines(), 2)
        self.delayDisplay("passed")

    def test_directionalColors(self):
        self.delayDisplay("test_directionalColors")
        sl = [np.array([[0,0,0],[10,0,0]], dtype=np.float32)]  # purely along X
        colors = TractographyTRXLogic._computeDirectionalColors(sl)
        self.assertEqual(colors.shape, (2, 3))
        # X-aligned → R should be 255, G and B should be 0
        self.assertEqual(colors[0, 0], 255)
        self.assertEqual(colors[0, 1], 0)
        self.assertEqual(colors[0, 2], 0)
        self.delayDisplay("passed")

    def test_slabFilter(self):
        self.delayDisplay("test_slabFilter")
        streamlines = [
            np.array([[0,0, 0.0],[1,0, 0.0]], dtype=np.float32),
            np.array([[0,0, 5.0],[1,0, 5.0]], dtype=np.float32),
            np.array([[0,0,-0.5],[1,0,-0.5]], dtype=np.float32),
        ]
        origin = np.array([0,0,0], dtype=np.float64)
        normal = np.array([0,0,1], dtype=np.float64)
        idx, kept = TractographyTRXLogic._filterBySlab(streamlines, origin, normal, 1.0)
        self.assertEqual(len(kept), 2)
        self.assertEqual(idx, [0, 2])
        self.delayDisplay("passed")

    def test_dpsScalars(self):
        self.delayDisplay("test_dpsScalars")
        logic = TractographyTRXLogic()
        streamlines = [
            np.array([[0,0,0],[1,0,0]], dtype=np.float32),
            np.array([[0,0,1],[1,0,1]], dtype=np.float32),
        ]
        dps = {"fa": np.array([0.3, 0.9], dtype=np.float32)}
        # Manually inject node data to test scalar building
        nodeID = "test"
        logic._nodeStreamlines[nodeID] = streamlines
        logic._nodeFields[nodeID] = {"dps": dps, "dpv": {}}
        scalars = logic._buildScalars(nodeID, "scalar", "dps", "fa", [0, 1])
        self.assertEqual(len(scalars), 4)             # 2 verts each
        self.assertAlmostEqual(scalars[0], 0.3, places=5)
        self.assertAlmostEqual(scalars[2], 0.9, places=5)
        self.delayDisplay("passed")
