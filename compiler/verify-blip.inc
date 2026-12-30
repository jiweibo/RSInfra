// RFC 0034. The two BLIP entries share a row order, not a sequence length.
// Check the closed tensor form before and after binding the unpack implementation.
static LogicalResult verifyBlip(func::FuncOp fn, bool encode) {
  if (!fn.getBody().hasOneBlock() || fn.getName() != (encode ? "encode" : "extend") ||
      fn.getNumArguments() != (encode ? 199 : 303) || fn.getNumResults() != (encode ? 2 : 25))
    return fn.emitError("invalid BLIP signature");
  Builder b(fn.getContext());
  constexpr int64_t any = ShapedType::kDynamic;
  auto f32 = [&](ArrayRef<int64_t> shape) { return RankedTensorType::get(shape, b.getF32Type()); };
  auto h = f32({any, 768}), image = f32({577, 768}), state = f32({any, 12, 64});
  auto scores = f32({any, 30524});
  auto arg = [&](unsigned i) { return fn.getArgument(i); };
  auto field = [&](unsigned i, StringRef role, StringRef name, Type type) {
    auto label = fn.getArgAttrOfType<StringAttr>(i, role);
    return label && label.getValue() == name && fn.getArgAttrDict(i).size() == 1 && arg(i).getType() == type;
  };
  // The Python importer verifies the full parameter manifest against the pinned file.
  // Here the order is part of the ABI, including equal-shaped K/V projections.
  llvm::StringSet<> names;
  for (unsigned i = encode ? 1 : 6; i < (encode ? 199 : 279); ++i) {
    auto name = fn.getArgAttrOfType<StringAttr>(i, "rsi.weight");
    auto t = dyn_cast<RankedTensorType>(arg(i).getType());
    if (!name || name.getValue().empty() || !names.insert(name.getValue()).second ||
        fn.getArgAttrDict(i).size() != 1 || !t || !t.hasStaticShape() || !t.getElementType().isF32())
      return fn.emitError("invalid BLIP parameter");
  }
  auto it = fn.front().begin();
  auto call = [&](StringRef symbol, StringRef site, ArrayRef<Value> inputs, ArrayRef<Type> results,
                  unsigned start = 0, unsigned count = 0) -> func::CallOp {
    if (it == fn.front().end())
      return {};
    auto op = dyn_cast<func::CallOp>(&*it++);
    if (!op || op.getCallee() != symbol || tag(op, "rsi.site") != site || op->hasAttr("rsi.effect") ||
        op.getNumOperands() != inputs.size() + count || !llvm::equal(op.getResultTypes(), results) ||
        !llvm::equal(op.getOperands().take_front(inputs.size()), inputs))
      return {};
    for (unsigned j = 0; j < count; ++j)
      if (op.getOperand(inputs.size() + j) != arg(start + j))
        return {};
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(op, op.getCalleeAttr());
    if (!decl || !decl.isExternal() || decl->hasAttr("rsi.effect") ||
        tag(decl, "rsi.contract") != ("blip." + symbol + "@1").str())
      return {};
    if (symbol == "unpack_kv" && !decl->hasAttr("rsi.native") && !decl->hasAttr("rsi.impl"))
      return op;
    if (!decl->hasAttrOfType<UnitAttr>("rsi.native") || tag(decl, "rsi.impl") != ("torch." + symbol).str())
      return {};
    return op;
  };
  auto returns = [&](ArrayRef<Value> expected) {
    if (it == fn.front().end())
      return false;
    auto ret = dyn_cast<func::ReturnOp>(&*it);
    return ret && llvm::equal(ret.getOperands(), expected);
  };
  if (encode) {
    if (!field(0, "rsi.input", "pixels", f32({1, 3, 384, 384})))
      return fn.emitError("wrong BLIP pixels");
    auto x = call("patch", "vision.patches", {arg(0)}, {image}, 1, 4);
    if (!x)
      return fn.emitError("wrong BLIP patch projection");
    for (unsigned i = 0; i < 12; ++i) {
      std::string site = "vision.layers[" + std::to_string(i) + "].";
      x = call("vision_attention", site + "attention", {x.getResult(0)}, {image}, 5 + 16 * i, 6);
      if (!x)
        return fn.emitError("wrong BLIP vision attention");
      x = call("vision_mlp", site + "mlp", {x.getResult(0)}, {image}, 11 + 16 * i, 6);
      if (!x)
        return fn.emitError("wrong BLIP vision MLP");
    }
    x = call("vision_norm", "vision.output", {x.getResult(0)}, {image}, 197, 2);
    if (!x)
      return fn.emitError("wrong BLIP vision readout");
    SmallVector<Value> pairs;
    for (unsigned i = 0; i < 12; ++i) {
      auto kv = call("project_kv", "memory.layers[" + std::to_string(i) + "].project",
                     {x.getResult(0)}, {image, image}, 17 + 16 * i, 4);
      if (!kv)
        return fn.emitError("wrong BLIP projection inputs");
      pairs.append(kv.getResults().begin(), kv.getResults().end());
    }
    auto concat = dyn_cast<tensor::ConcatOp>(&*it++);
    if (!concat || concat.getDim() != 1 || !llvm::equal(concat->getOperands(), pairs) ||
        concat.getType() != f32({577, 18432}) || !returns({x.getResult(0), concat.getResult()}))
      return fn.emitError("wrong BLIP memory layout");
    return success();
  }
  const StringRef roles[] = {"tokens", "positions", "segments", "readouts", "past_splits"};
  for (unsigned i = 0; i < 5; ++i)
    if (!field(i, "rsi.input", roles[i], RankedTensorType::get({any}, b.getIntegerType(i == 2 || i == 3 ? 32 : 64))))
      return fn.emitError("wrong BLIP decoder field");
  if (!field(5, "rsi.input", "read_only_memory", f32({any, 18432})))
    return fn.emitError("wrong BLIP memory field");
  auto memory = call("unpack_kv", "memory.unpack", {arg(5)}, SmallVector<Type>(24, h));
  auto word = call("embed", "embedding", {arg(0), arg(6)}, {h});
  auto pos = call("position", "text_positions", {arg(1), arg(7)}, {h});
  if (!memory || !word || !pos)
    return fn.emitError("invalid BLIP memory or embedding import");
  auto add = dyn_cast<arith::AddFOp>(&*it++);
  if (!add || add.getLhs() != word.getResult(0) || add.getRhs() != pos.getResult(0))
    return fn.emitError("wrong BLIP learned positions");
  auto x = call("norm", "input_norm", {add.getResult(), arg(2)}, {h}, 8, 2);
  if (!x)
    return fn.emitError("wrong BLIP input norm");
  SmallVector<Value> outputs(1);
  for (unsigned i = 0; i < 12; ++i) {
    std::string site = "decoder.layers[" + std::to_string(i) + "].";
    unsigned k = 279 + 2 * i;
    x = call("self_attention", site + "self_attention",
             {x.getResult(0), arg(2), arg(4), arg(k), arg(k + 1)}, {h, state, state}, 10 + 22 * i, 10);
    if (!x)
      return fn.emitError("wrong BLIP self attention");
    for (unsigned j = 0; j < 2; ++j) {
      std::string name = "layer" + std::to_string(i) + (j ? ".v" : ".k");
      unsigned r = outputs.size();
      if (!field(k + j, "rsi.state", name, state) || fn.getResultAttr(r, "rsi.state") != b.getStringAttr(name) ||
          fn.getResultAttr(r, "rsi.update") != b.getStringAttr("append") || fn.getResultAttrDict(r).size() != 2)
        return fn.emitError("invalid BLIP state declaration");
      outputs.push_back(x.getResult(j + 1));
    }
    x = call("cross_attention", site + "cross_attention",
             {x.getResult(0), arg(2), memory.getResult(2 * i), memory.getResult(2 * i + 1)}, {h}, 20 + 22 * i, 6);
    if (!x)
      return fn.emitError("wrong BLIP cross attention");
    x = call("mlp", site + "mlp", {x.getResult(0), arg(2)}, {h}, 26 + 22 * i, 6);
    if (!x)
      return fn.emitError("wrong BLIP decoder MLP");
  }
  auto logits = call("head", "tied_head", {x.getResult(0), arg(2), arg(274), arg(275), arg(276),
                                           arg(277), arg(278), arg(6)}, {scores});
  if (!logits)
    return fn.emitError("wrong BLIP tied head");
  auto readout = call("select", "readout", {logits.getResult(0), arg(3)}, {scores});
  if (!readout)
    return fn.emitError("wrong BLIP readout");
  outputs[0] = readout.getResult(0);
  if (!returns(outputs))
    return fn.emitError("wrong BLIP state return");
  return success();
}
