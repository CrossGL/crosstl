// Dispatch four lanes through one table of four independently backed Metal buffers.
import Foundation
import Metal

func run() throws {
    let args = CommandLine.arguments
    guard #available(macOS 13.0, *), args.count == 5,
          let device = MTLCreateSystemDefaultDevice(), device.argumentBuffersSupport == .tier2,
          let queue = device.makeCommandQueue() else {
        fatalError("The buffer table requires macOS 13 and a Tier 2 Metal device")
    }
    let library = try device.makeLibrary(URL: URL(fileURLWithPath: args[1]))
    guard let function = library.makeFunction(name: args[2]) else {
        fatalError("Missing compute entry point")
    }
    let pipeline = try device.makeComputePipelineState(function: function)

    func shared(_ bytes: UnsafeRawBufferPointer) -> MTLBuffer {
        guard let base = bytes.baseAddress,
              let buffer = device.makeBuffer(bytes: base, length: bytes.count, options: .storageModeShared) else {
            fatalError("Cannot allocate a shared buffer")
        }
        return buffer
    }

    let input = try Data(contentsOf: URL(fileURLWithPath: args[3]))
    guard input.count == 64 else { fatalError("Expected four rows of four uints") }
    let rows = (0..<4).map { i in
        input.subdata(in: (i * 16)..<((i + 1) * 16)).withUnsafeBytes(shared)
    }
    // Each argument buffer slot contains one device pointer. Use a different
    // order from the backing rows so indexing the rows directly cannot pass.
    let addresses = [2, 0, 3, 1].map { rows[$0].gpuAddress }
    let table = addresses.withUnsafeBytes(shared)

    guard let command = queue.makeCommandBuffer(),
          let encoder = command.makeComputeCommandEncoder() else {
        fatalError("Cannot encode the compute dispatch")
    }
    encoder.setComputePipelineState(pipeline)
    for row in rows {
        encoder.useResource(row, usage: [.read, .write])
    }
    encoder.setBuffer(table, offset: 0, index: 2)
    encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else {
        fatalError("Dispatch failed: \(String(describing: command.error))")
    }
    var output = Data()
    for row in rows {
        output.append(Data(bytes: row.contents(), count: row.length))
    }
    try output.write(to: URL(fileURLWithPath: args[4]))
}

try run()
