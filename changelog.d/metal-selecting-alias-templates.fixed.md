- Metal alias templates that select a structure, such as `template <bool B> using Frag = conditional_t<B, Wide, Small>;`,
  are resolved where a member type of the selected structure decides a call, as in PyTorch's `MppAttention.h`. The call
  was refused with "did not bind consistently".
