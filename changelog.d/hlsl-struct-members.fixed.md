HLSL input: a derived struct keeps the fields and member functions of its base,
which were dropped. Overloaded member functions run the overload that the call
selects, `static const` members and member operators such as `operator*`
translate, and a derived value converts to its base struct.
