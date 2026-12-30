// RFC 0030. The issuer supplies current, extent and exclusivity. An index alone
// never grants access. The resource names are local to resource.access@1.
module {
  func.func @access(%issued: index, %current: index, %first: index, %last: index, %extent: index,
                    %write: i1, %writable: i1, %exclusive: i1) -> i1 attributes {
    rsi.contract = "resource.access@1",
    rsi.resources = {
      weight = {owner = "model", generation = "model", unit = "byte", borrow = "shared", access = "read"},
      adapter = {owner = "catalog", generation = "version", unit = "byte", borrow = "shared", access = "read"},
      feature = {owner = "cache", generation = "producer", unit = "row", borrow = "shared", access = "read"},
      state = {owner = "store", generation = "epoch", unit = "row", borrow = "shared", access = "read"},
      private = {owner = "store", generation = "allocation", unit = "row", borrow = "exclusive", access = "write"},
      workspace = {owner = "plan", generation = "submission", unit = "byte", borrow = "exclusive", access = "write"}
    }} {
    %zero = arith.constant 0 : index
    %live = arith.cmpi ugt, %issued, %zero : index
    %same = arith.cmpi eq, %issued, %current : index
    %valid = arith.andi %live, %same : i1
    %ordered = arith.cmpi ule, %first, %last : index
    %fits = arith.cmpi ule, %last, %extent : index
    %range = arith.andi %ordered, %fits : i1
    %mode = arith.cmpi eq, %write, %writable : i1
    %yes = arith.constant true
    %read = arith.xori %write, %yes : i1
    %available = arith.ori %read, %exclusive : i1
    %rights = arith.andi %mode, %available : i1
    %bound = arith.andi %valid, %range : i1
    %ok = arith.andi %bound, %rights : i1
    return %ok : i1
  }

  // A feature borrow materializes just the requested rows in a fresh tensor.
  // Narrow to bytes only after validating the row range against the live source.
  func.func private @window(%base: memref<?xi8>, %at: index, %n: index)
      -> memref<?xi8, strided<[1], offset: ?>> {
    %s = memref.subview %base[%at] [%n] [1] : memref<?xi8> to memref<?xi8, strided<[1], offset: ?>>
    return %s : memref<?xi8, strided<[1], offset: ?>>
  }
  func.func private @move(%out: memref<?xi8>, %in: memref<?xi8, strided<[1], offset: ?>>) {
    memref.copy %in, %out : memref<?xi8, strided<[1], offset: ?>> to memref<?xi8>
    return
  }
  func.func private @extract(%out: memref<?xi8>, %base: memref<?xi8>, %at: index, %n: index) {
    %view = func.call @window(%base, %at, %n) : (memref<?xi8>, index, index) -> memref<?xi8, strided<[1], offset: ?>>
    func.call @move(%out, %view) : (memref<?xi8>, memref<?xi8, strided<[1], offset: ?>>) -> ()
    return
  }
  func.func @borrow(%source: memref<?xi8> {rsi.resource = "feature", rsi.effect = "read"},
                    %offset: index, %bytes: index,
                    %out: memref<?xi8> {rsi.effect = "write.fresh"})
      attributes {rsi.contract = "resource.borrow@1"} {
    func.call @extract(%out, %source, %offset, %bytes) : (memref<?xi8>, memref<?xi8>, index, index) -> ()
    return
  }
}
