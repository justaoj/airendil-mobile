package kr.snu.airendil.ble

import android.annotation.SuppressLint
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.os.Build
import android.os.ParcelUuid
import java.util.UUID

/**
 * Standard BLE Heart Rate Service client (0x180D / 0x2A37). A Xiaomi band shows up as a
 * heart-rate sensor after "Share HR" is turned on in the band's settings. It sends a
 * rate (about 1 per second) and, on most Xiaomi firmware, no RR intervals, so it is a
 * live HR check, not beat-level ground truth.
 */
@SuppressLint("MissingPermission")
class BandHr(ctx: Context, private val onHr: (hr: Int, rr: IntArray) -> Unit, private val onStatus: (String) -> Unit) {
    companion object {
        val HRS: UUID = UUID.fromString("0000180d-0000-1000-8000-00805f9b34fb")
        val HRM: UUID = UUID.fromString("00002a37-0000-1000-8000-00805f9b34fb")
        val CCCD: UUID = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

        /** Heart Rate Measurement: flags, HR (u8 or u16), [energy u16], [RR u16 ...]. */
        fun parse(v: ByteArray): Pair<Int, IntArray> {
            val flags = v[0].toInt()
            var i = 1
            val hr = if (flags and 1 != 0) { val x = (v[1].toInt() and 0xFF) or ((v[2].toInt() and 0xFF) shl 8); i = 3; x }
                     else { i = 2; v[1].toInt() and 0xFF }
            if (flags and 0x08 != 0) i += 2
            val rr = ArrayList<Int>()
            if (flags and 0x10 != 0) while (i + 1 < v.size) { rr.add((v[i].toInt() and 0xFF) or ((v[i + 1].toInt() and 0xFF) shl 8)); i += 2 }
            return hr to rr.toIntArray()
        }
    }

    class Found(val device: BluetoothDevice, val name: String, val rssi: Int, val hrs: Boolean)

    private val ctx = ctx.applicationContext
    private val adapter = (ctx.getSystemService(Context.BLUETOOTH_SERVICE) as BluetoothManager).adapter
    private var gatt: BluetoothGatt? = null
    private var scanCb: ScanCallback? = null
    val found = LinkedHashMap<String, Found>()

    fun scan(onUpdate: () -> Unit) {
        val sc = adapter?.bluetoothLeScanner ?: run { onStatus("Bluetooth is off"); return }
        stopScan()
        found.clear()
        val cb = object : ScanCallback() {
            override fun onScanResult(type: Int, r: ScanResult) {
                val uuids = r.scanRecord?.serviceUuids.orEmpty()
                val name = r.scanRecord?.deviceName ?: r.device.name ?: ""
                val hrs = uuids.contains(ParcelUuid(HRS))
                if (hrs || name.contains("Band", true) || name.contains("Xiaomi", true)) {
                    found[r.device.address] = Found(r.device, name.ifEmpty { r.device.address }, r.rssi, hrs)
                    onUpdate()
                }
            }
        }
        scanCb = cb
        sc.startScan(null, ScanSettings.Builder().setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY).build(), cb)
        onStatus("Scanning for heart-rate sensors (turn on Share HR on the band)")
    }

    fun stopScan() { scanCb?.let { adapter?.bluetoothLeScanner?.stopScan(it) }; scanCb = null }

    fun connect(dev: BluetoothDevice) {
        stopScan()
        disconnect()
        onStatus("Connecting to ${dev.address}")
        gatt = if (Build.VERSION.SDK_INT >= 23) dev.connectGatt(ctx, false, cb, BluetoothDevice.TRANSPORT_LE) else dev.connectGatt(ctx, false, cb)
    }

    fun disconnect() { gatt?.disconnect(); gatt?.close(); gatt = null }

    private val cb = object : BluetoothGattCallback() {
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, state: Int) {
            if (state == BluetoothProfile.STATE_CONNECTED) { onStatus("Connected, reading services"); g.discoverServices() }
            else if (state == BluetoothProfile.STATE_DISCONNECTED) onStatus("Band disconnected (status $status)")
        }

        @Suppress("DEPRECATION")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            val ch = g.getService(HRS)?.getCharacteristic(HRM)
            if (ch == null) { onStatus("No Heart Rate Service: turn on Share HR on the band"); return }
            g.setCharacteristicNotification(ch, true)
            val d = ch.getDescriptor(CCCD) ?: return
            if (Build.VERSION.SDK_INT >= 33) g.writeDescriptor(d, BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE)
            else { d.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE; g.writeDescriptor(d) }
            onStatus("Band HR streaming")
        }

        override fun onCharacteristicChanged(g: BluetoothGatt, c: BluetoothGattCharacteristic, value: ByteArray) {
            if (c.uuid == HRM && value.size >= 2) { val (hr, rr) = parse(value); onHr(hr, rr) }
        }

        @Deprecated("Deprecated in Java")
        @Suppress("DEPRECATION")
        override fun onCharacteristicChanged(g: BluetoothGatt, c: BluetoothGattCharacteristic) {
            if (Build.VERSION.SDK_INT < 33) onCharacteristicChanged(g, c, c.value ?: return)
        }
    }
}
